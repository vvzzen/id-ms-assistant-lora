"""LoRA fine-tune with TRL's SFTTrainer.

Each training row is a prompt/completion pair:
  prompt     = chat-templated system prompt + user command (zero-shot, same prompt as evaluation)
  completion = the gold JSON + EOS
Loss is computed on the completion only.

    python scripts/train_lora.py --out outputs/qwen3-1.7b-lora
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prompting import label_to_json, render_prompt  # noqa: E402
from src.runtime import DEFAULT_MODEL, pick_device_and_dtype, read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="pin a model commit hash (recommended with --trust-remote-code)")
    ap.add_argument("--trust-remote-code", action="store_true", help="needed for models with custom code, e.g. LiquidAI/LFM3-1.7B")
    ap.add_argument("--train", default=str(ROOT / "data" / "train.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--max-steps", type=int, default=-1, help="override epochs (smoke tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    device, dtype = pick_device_and_dtype()
    print(f"device={device} dtype={dtype} model={args.model}")

    # Guard: never train on the test set.
    test_texts = {r["text"] for r in read_jsonl(ROOT / "data" / "test.jsonl")}
    train_rows = read_jsonl(args.train)
    assert not any(r["text"] in test_texts for r in train_rows), "test example found in training data"

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code, revision=args.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = Dataset.from_list(
        [
            {
                "prompt": render_prompt(tok, r["text"]),
                "completion": label_to_json(r["label"]) + tok.eos_token,
            }
            for r in train_rows
        ]
    ).shuffle(seed=args.seed)
    lengths = [len(tok(p + c, add_special_tokens=False)["input_ids"]) for p, c in zip(ds["prompt"], ds["completion"])]
    print(f"{len(ds)} examples, tokens/example max={max(lengths)} mean={sum(lengths) / len(lengths):.0f}")
    assert max(lengths) <= args.max_length, "raise --max-length; examples would be truncated"
    print("---- example ----\n" + ds[0]["prompt"] + ds[0]["completion"] + "\n-----------------")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=args.trust_remote_code, revision=args.revision)

    steps_per_epoch = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    use_cuda = device == "cuda"

    config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)),
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        max_length=args.max_length,
        completion_only_loss=True,
        gradient_checkpointing=True,
        fp16=use_cuda and dtype == torch.float16,
        bf16=use_cuda and dtype == torch.bfloat16,
    )
    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=ds, processing_class=tok, peft_config=peft_config)
    trainer.model.print_trainable_parameters()

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    print(f"training took {minutes:.1f} min")

    trainer.save_model(args.out)  # adapter weights + adapter_config.json
    tok.save_pretrained(args.out)
    meta = {
        "base_model": args.model,
        "train_examples": len(ds),
        "train_minutes": round(minutes, 1),
        "device": device,
        **{k: v for k, v in vars(args).items() if k not in ("out", "train")},
        "log_history": trainer.state.log_history,
    }
    Path(args.out, "training_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved adapter -> {args.out}")


if __name__ == "__main__":
    main()
