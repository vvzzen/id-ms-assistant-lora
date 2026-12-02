"""Run a model (base, or base + LoRA adapter) on a split and save raw outputs.

Baseline (few-shot, base model):
    python scripts/predict.py --shots 8 --out results/baseline_fewshot.jsonl
Fine-tuned (zero-shot, same system prompt):
    python scripts/predict.py --adapter outputs/qwen3-1.7b-lora --out results/finetuned.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prompting import pick_few_shot, render_prompt  # noqa: E402
from src.runtime import DEFAULT_MODEL, pick_device_and_dtype, read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="pin a model commit hash (recommended with --trust-remote-code)")
    ap.add_argument("--trust-remote-code", action="store_true", help="needed for models with custom code, e.g. LiquidAI/LFM3-1.7B")
    ap.add_argument("--adapter", default=None, help="path or Hub id of a LoRA adapter")
    ap.add_argument("--data", default=str(ROOT / "data" / "test.jsonl"))
    ap.add_argument("--train", default=str(ROOT / "data" / "train.jsonl"), help="few-shot pool")
    ap.add_argument("--shots", type=int, default=0, help="0 or 8 (one example per action)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--no-cache", action="store_true",
                    help="disable the KV cache (slower); needed for LFM3, whose remote code breaks cached decoding")
    ap.add_argument("--limit", type=int, default=None, help="evenly spaced subset of N rows (smoke tests)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device, dtype = pick_device_and_dtype()
    print(f"device={device} dtype={dtype} model={args.model} adapter={args.adapter} shots={args.shots}")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code, revision=args.revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=args.trust_remote_code, revision=args.revision).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()

    rows = read_jsonl(args.data)
    if args.limit:  # evenly spaced subset so every style is represented
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    few_shot = []
    if args.shots:
        few_shot = pick_few_shot(read_jsonl(args.train))[: args.shots]
        test_ids = {r["id"] for r in rows}
        assert not any(ex["id"] in test_ids for ex in few_shot), "few-shot examples must come from train"
        print("few-shot ids:", [ex["id"] for ex in few_shot])

    prompts = [render_prompt(tok, r["text"], few_shot) for r in rows]
    print("---- first prompt ----\n" + prompts[0] + "\n----------------------")

    outputs, t0 = [], time.time()
    for i in range(0, len(prompts), args.batch_size):
        batch = tok(prompts[i : i + args.batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(
                **batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=not args.no_cache,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = gen[:, batch["input_ids"].shape[1] :]
        outputs.extend(tok.batch_decode(new_tokens, skip_special_tokens=True))
        print(f"  {min(i + args.batch_size, len(prompts))}/{len(prompts)}  ({time.time() - t0:.0f}s)")

    preds = [{**r, "output": o.strip()} for r, o in zip(rows, outputs)]
    write_jsonl(args.out, preds)
    print(f"wrote {len(preds)} predictions -> {args.out}")
    for p in preds[:3]:
        print(f"  {p['text']!r}\n    -> {p['output']!r}")


if __name__ == "__main__":
    main()
