"""Score one or more prediction files and write comparison tables.

    python scripts/evaluate.py \
        baseline_0shot=results/baseline_0shot.jsonl \
        baseline_8shot=results/baseline_8shot.jsonl \
        finetuned=results/finetuned.jsonl

Writes results/metrics_<name>.json and results/results.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate  # noqa: E402
from src.runtime import read_jsonl  # noqa: E402
from src.schema import STYLES  # noqa: E402

COLUMNS = [
    ("valid_json", "Valid JSON"),
    ("intent_acc", "Action acc."),
    ("slot_recall", "Slot acc."),
    ("slot_f1", "Slot F1"),
    ("exact_match", "Exact match"),
]
STYLE_NAMES = {
    "formal_id": "Formal Indonesian",
    "jakarta_slang": "Jakarta slang",
    "malay": "Malay",
    "code_switch": "Code-switch",
}


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path/to/predictions.jsonl")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        r = evaluate(read_jsonl(path))
        results[name] = r
        (out / f"metrics_{name}.json").write_text(
            json.dumps({k: v for k, v in r.items() if k != "examples"}, indent=2)
        )

    md = ["# Results", "", f"Test set: {next(iter(results.values()))['overall']['n']} examples.", ""]
    md += ["## Overall", ""]
    md.append(
        table(
            ["Run"] + [c for _, c in COLUMNS],
            [[name] + [pct(r["overall"][k]) for k, _ in COLUMNS] for name, r in results.items()],
        )
    )
    for key, label in [("valid_json", "Valid JSON"), ("intent_acc", "Action accuracy"),
                       ("slot_recall", "Slot accuracy"), ("exact_match", "Exact match")]:
        md += ["", f"## {label} by language style", ""]
        md.append(
            table(
                ["Run"] + [STYLE_NAMES[s] for s in STYLES],
                [[name] + [pct(r["by_style"].get(s, {}).get(key)) for s in STYLES] for name, r in results.items()],
            )
        )
    md += ["", "## Exact match by action", ""]
    intents = list(next(iter(results.values()))["by_intent"])
    md.append(
        table(
            ["Run"] + intents,
            [[name] + [pct(r["by_intent"].get(i, {}).get("exact_match")) for i in intents] for name, r in results.items()],
        )
    )
    md += [
        "",
        "Slot acc. = share of gold slots (time, date, recipient, ...) predicted correctly. "
        "Structured slots need an exact match; free-text slots need token F1 >= 0.8. "
        "Exact match = right action, every slot right, no extra slots.",
    ]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
