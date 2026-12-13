"""v2 quantization study: merge the v2 adapter, convert to MLX at several precisions, and score them,
with and without schema-constrained JSON decoding.

    python v2/scripts/quant_eval.py merge   --adapter <dir> --out /content/merged-v2
    python v2/scripts/quant_eval.py convert --merged /content/merged-v2 --out-dir /content/mlx
    python v2/scripts/quant_eval.py eval    --model /content/mlx/q4g64 --data v2/data/dev.jsonl --out x.jsonl [--constrained]

Runs anywhere mlx-lm runs (Apple silicon, or Linux with the mlx CPU/CUDA wheels on Colab). Greedy decoding,
batch size 1, same prompt as scripts/predict.py, max 128 new tokens.

Constrained decoding: at every step the highest-scoring token that keeps the output a valid prefix of a
schema-valid action object is taken (flat JSON object, "intent" first and one of the 8 actions, only that
action's slot names, enum/date values from their lists, times as HH:MM, durations as digits, required slots
present before "}"). Only the top-k tokens by logit are checked (k=20, widened to 400 if none fits), so this is
exactly constrained greedy decoding whenever a valid token is in the top 400. The model still chooses every value;
the constraint only removes outputs the schema could never accept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.prompting import render_prompt  # noqa: E402
from src.runtime import read_jsonl, write_jsonl  # noqa: E402
from src.schema import ACTIONS, DATE_VALUES  # noqa: E402

# --------------------------------------------------------------------------- #
# Schema prefix checker
# --------------------------------------------------------------------------- #
INVALID, PREFIX, COMPLETE = 0, 1, 2
_TIME_SHAPE = "dd:dd"


def _allowed_values(intent: str | None, key: str):
    if key == "intent":
        return list(ACTIONS)
    spec = ACTIONS[intent]["slots"][key]
    if spec["kind"] == "date":
        return DATE_VALUES
    if spec["kind"] == "enum":
        return spec["values"]
    return None


def _time_prefix_ok(v: str) -> bool:
    if len(v) > 5:
        return False
    for ch, shape in zip(v, _TIME_SHAPE):
        if shape == "d" and not ch.isdigit():
            return False
        if shape == ":" and ch != ":":
            return False
    if len(v) >= 2 and int(v[:2]) > 23:
        return False
    if len(v) >= 4 and int(v[3]) > 5:
        return False
    return True


def check(s: str) -> int:
    """INVALID, PREFIX (could still become valid) or COMPLETE (a whole valid object, maybe trailing spaces)."""
    i, n = 0, len(s)

    def ws(j):
        while j < n and s[j] in " \t\n\r":
            j += 1
        return j

    i = ws(i)
    if i == n:
        return PREFIX
    if s[i] != "{":
        return INVALID
    i += 1
    intent, used = None, set()
    while True:
        i = ws(i)
        if i == n:
            return PREFIX
        # key
        if s[i] != '"':
            return INVALID
        j = s.find('"', i + 1)
        allowed_keys = ["intent"] if intent is None else [k for k in ACTIONS[intent]["slots"] if k not in used]
        if j == -1:
            part = s[i + 1:]
            return PREFIX if any(k.startswith(part) for k in allowed_keys) else INVALID
        key = s[i + 1:j]
        if key not in allowed_keys:
            return INVALID
        i = ws(j + 1)
        if i == n:
            return PREFIX
        if s[i] != ":":
            return INVALID
        i = ws(i + 1)
        if i == n:
            return PREFIX
        kind = "intent" if key == "intent" else ACTIONS[intent]["slots"][key]["kind"]
        if kind == "int":
            j = i
            while j < n and s[j].isdigit():
                j += 1
            if j == i or s[i] == "0":
                return INVALID if j < n or s[i] == "0" else PREFIX
            if j == n:
                return PREFIX
            i = j
        else:
            if s[i] != '"':
                return INVALID
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\":
                    j += 1
                elif s[j] in "\n\r":
                    return INVALID
                j += 1
            val = s[i + 1:min(j, n)]
            values = _allowed_values(intent, key)
            closed = j < n
            if values is not None:
                if closed and val not in values:
                    return INVALID
                if not closed and not any(v.startswith(val) for v in values):
                    return INVALID
            elif kind == "time":
                if not _time_prefix_ok(val) or (closed and len(val) != 5):
                    return INVALID
            elif kind == "text" and closed and not val.strip():
                return INVALID
            if not closed:
                return PREFIX
            i = j + 1
        if key == "intent":
            intent = val
        else:
            used.add(key)
        i = ws(i)
        if i == n:
            return PREFIX
        if s[i] == ",":
            i += 1
            continue
        if s[i] == "}":
            required = [k for k, sp in ACTIONS[intent]["slots"].items() if sp.get("required")]
            if any(k not in used for k in required):
                return INVALID
            return COMPLETE if ws(i + 1) == n else INVALID
        return INVALID


def make_constraint(tokenizer, prompt_len: int, eos_ids: set[int]):
    import mlx.core as mx

    def processor(tokens, logits):
        gen = tokens[prompt_len:].tolist() if tokens.size > prompt_len else []
        text = tokenizer.decode(gen) if gen else ""
        state = check(text)
        row = logits[0] if logits.ndim == 2 else logits
        if state == COMPLETE:
            choice = next(iter(eos_ids))
        else:
            choice = None
            for k in (20, 400):
                order = mx.argsort(-row)[:k].tolist()
                for tid in order:
                    if tid in eos_ids:
                        continue
                    if check(tokenizer.decode(gen + [tid])) != INVALID:
                        choice = tid
                        break
                if choice is not None:
                    break
            if choice is None:  # nothing fits: leave the model alone
                return logits
        mask = mx.full(row.shape, -1e9, dtype=row.dtype)
        mask[choice] = 0.0
        return (row + mask).reshape(logits.shape)

    return processor


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_merge(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload().to(torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(args.adapter)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "merge_meta.json").write_text(json.dumps({"base": args.base, "adapter": str(args.adapter)}, indent=2))
    print("merged ->", out)


QUANTS = {  # name: (bits, group size)
    "q4g64": (4, 64),   # mlx_lm.convert default, what v1's on-device app used
    "q4g32": (4, 32),
    "q8g64": (8, 64),
}


def cmd_convert(args):
    from mlx_lm import convert

    for name in args.only or QUANTS:
        bits, gs = QUANTS[name]
        out = Path(args.out_dir) / name
        if out.exists():
            print("exists", out)
            continue
        convert(args.merged, mlx_path=str(out), quantize=True, q_bits=bits, q_group_size=gs)
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
        print(f"{name}: {size:.2f} GB -> {out}")


def cmd_eval(args):
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(args.model)
    sampler = make_sampler(temp=0.0)
    eos = set(tok.eos_token_ids) if hasattr(tok, "eos_token_ids") else {tok.eos_token_id}
    rows = read_jsonl(args.data)[: args.limit] if args.limit else read_jsonl(args.data)
    preds, t_all = [], time.time()
    for i, row in enumerate(rows):
        ids = tok.encode(render_prompt(tok, row["text"]), add_special_tokens=False)
        procs = [make_constraint(tok, len(ids), eos)] if args.constrained else None
        text = ""
        for resp in stream_generate(model, tok, ids, max_tokens=128, sampler=sampler, logits_processors=procs):
            text += resp.text
        preds.append({**row, "output": text.strip(), "backend": f"mlx_{Path(args.model).name}" + ("_constrained" if args.constrained else "")})
        if i < 2 or (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)} ({time.time() - t_all:.0f}s) {row['text']!r} -> {text.strip()!r}", flush=True)
    write_jsonl(args.out, preds)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", default="Qwen/Qwen3-1.7B")
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--merged", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--only", nargs="*")
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--data", default=str(ROOT / "data" / "test.jsonl"))
    e.add_argument("--out", required=True)
    e.add_argument("--constrained", action="store_true")
    e.add_argument("--limit", type=int)
    args = ap.parse_args()
    {"merge": cmd_merge, "convert": cmd_convert, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
