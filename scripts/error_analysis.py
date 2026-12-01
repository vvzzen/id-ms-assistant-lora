"""Group the failures of a run, and (optionally) compare it with a baseline.

    python scripts/error_analysis.py results/finetuned.jsonl --baseline results/baseline_8shot.jsonl

Writes results/error_analysis.md: failure categories per language style, the
intent confusions, which slots break, and every failing example so you can read them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate  # noqa: E402
from src.runtime import read_jsonl  # noqa: E402
from src.schema import STYLES  # noqa: E402


def category(ex: dict) -> str:
    if not ex["valid_json"]:
        return "invalid JSON"
    if not ex["intent_correct"]:
        return "wrong action"
    missing = [s for s, g, p in ex["slot_errors"] if g is not None and p is None]
    wrong = [s for s, g, p in ex["slot_errors"] if g is not None and p is not None]
    extra = [s for s, g, p in ex["slot_errors"] if g is None]
    if wrong:
        return "wrong slot value"
    if missing:
        return "missing slot"
    if extra:
        return "extra slot"
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "error_analysis.md"))
    args = ap.parse_args()

    run = evaluate(read_jsonl(args.predictions))["examples"]
    md = [f"# Error analysis: `{Path(args.predictions).name}`", ""]

    # 1. category x style
    cats = ["invalid JSON", "wrong action", "wrong slot value", "missing slot", "extra slot"]
    counts = defaultdict(Counter)
    for ex in run:
        counts[ex["style"]][category(ex)] += 1
    md += ["## Failure types by style (count of examples)", "",
           "| Style | " + " | ".join(cats) + " | all failures |", "|" + "---|" * (len(cats) + 2)]
    for st in STYLES:
        fails = sum(counts[st][c] for c in cats)
        md.append(f"| {st} | " + " | ".join(str(counts[st][c]) for c in cats) + f" | {fails}/{sum(counts[st].values())} |")

    # 2. intent confusions
    conf = Counter((ex["gold"]["intent"], (ex["pred"] or {}).get("intent", "∅"))
                   for ex in run if ex["valid_json"] and not ex["intent_correct"])
    md += ["", "## Action confusions (gold → predicted)", ""]
    md += [f"- {g} → {p}: {n}" for (g, p), n in conf.most_common()] or ["- none"]

    # 3. which slots fail
    slot_fail = Counter()
    for ex in run:
        if ex["intent_correct"]:
            for s, g, p in ex["slot_errors"]:
                slot_fail[(s, "extra" if g is None else "missing" if p is None else "wrong")] += 1
    md += ["", "## Slot errors (when the action was right)", ""]
    md += [f"- {s} ({kind}): {n}" for (s, kind), n in slot_fail.most_common()] or ["- none"]

    # 4. fixed / regressed vs baseline
    if args.baseline:
        base = {ex["id"]: ex for ex in evaluate(read_jsonl(args.baseline))["examples"]}
        fixed = [ex for ex in run if ex["exact_match"] and not base[ex["id"]]["exact_match"]]
        regressed = [ex for ex in run if not ex["exact_match"] and base[ex["id"]]["exact_match"]]
        both = [ex for ex in run if not ex["exact_match"] and not base[ex["id"]]["exact_match"]]
        md += ["", f"## Versus `{Path(args.baseline).name}`", "",
               f"- fixed by fine-tuning: {len(fixed)}", f"- regressed: {len(regressed)}",
               f"- still failing in both: {len(both)}"]
        if regressed:
            md += ["", "### Regressions", ""]
            md += [f"- `{ex['id']}` {ex['text']!r}: `{ex['output']}`" for ex in regressed]

    # 5. every failing example
    md += ["", "## All failing examples", ""]
    for st in STYLES:
        fails = [ex for ex in run if ex["style"] == st and not ex["exact_match"]]
        md += [f"### {st} ({len(fails)})", ""]
        for ex in fails:
            errs = "; ".join(f"{s}: gold={g!r} pred={p!r}" for s, g, p in ex["slot_errors"]) or "-"
            md += [f"- `{ex['id']}` **{ex['text']}**",
                   f"  - gold: `{json.dumps(ex['gold'], ensure_ascii=False)}`",
                   f"  - output: `{ex['output']}`",
                   f"  - {category(ex)} — {errs}"]
        md.append("")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md) + "\n")
    print("\n".join(md[: 40]))
    print(f"... full report -> {args.out}")


if __name__ == "__main__":
    main()
