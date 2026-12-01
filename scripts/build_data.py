"""Validate the hand-editable raw files and build data/{train,test}.jsonl.

    python scripts/build_data.py            # build + checks
    python scripts/build_data.py --check    # verify test.jsonl still matches the frozen hash

Raw line format:  <command> => <intent> | slot=value | slot=value
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.schema import ACTIONS, STYLES, normalize_text, slot_kind, validate_label  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
STYLE_CODES = {"formal_id": "fid", "jakarta_slang": "jkt", "malay": "msa", "code_switch": "cs"}
NEAR_DUP_THRESHOLD = 0.75


def parse_line(line: str, where: str) -> dict:
    if "=>" not in line:
        raise ValueError(f"{where}: missing '=>'")
    text, rhs = (s.strip() for s in line.rsplit("=>", 1))
    parts = [p.strip() for p in rhs.split("|")]
    label: dict = {"intent": parts[0]}
    for part in parts[1:]:
        if "=" not in part:
            raise ValueError(f"{where}: bad slot {part!r}")
        key, value = (s.strip() for s in part.split("=", 1))
        if key in label:
            raise ValueError(f"{where}: duplicate slot {key!r}")
        label[key] = int(value) if slot_kind(parts[0], key) == "int" else value
    problems = validate_label(label)
    if problems:
        raise ValueError(f"{where}: " + "; ".join(problems))
    return {"text": text, "label": label}


def load_split(split: str) -> list[dict]:
    rows = []
    for style in STYLES:
        path = RAW / split / f"{style}.txt"
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = parse_line(line, f"{path.relative_to(ROOT)}:{n}")
            row["style"] = style
            rows.append(row)
    counters = collections.Counter()
    for row in rows:
        counters[row["style"]] += 1
        row["id"] = f"{split}-{STYLE_CODES[row['style']]}-{counters[row['style']]:03d}"
    return [{"id": r["id"], "style": r["style"], "text": r["text"], "label": r["label"]} for r in rows]


def trigrams(text: str) -> set[str]:
    t = f"  {normalize_text(text)}  "
    return {t[i : i + 3] for i in range(len(t) - 2)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify the frozen test-set hash")
    args = ap.parse_args()

    hash_file = OUT / "test.sha256"
    if args.check:
        ok = hash_file.exists() and hash_file.read_text().split()[0] == sha256(OUT / "test.jsonl")
        print("test set hash OK" if ok else "TEST SET CHANGED (or not frozen yet)")
        sys.exit(0 if ok else 1)

    train, test = load_split("train"), load_split("test")

    # 1. exact duplicates within and across splits
    seen: dict[str, str] = {}
    for row in test + train:
        key = normalize_text(row["text"])
        if key in seen:
            sys.exit(f"duplicate command: {row['id']} == {seen[key]}: {row['text']!r}")
        seen[key] = row["id"]

    # 2. near-duplicates between train and test (leakage guard)
    test_grams = [(t, trigrams(t["text"])) for t in test]
    leaks = []
    for tr in train:
        g = trigrams(tr["text"])
        for te, tg in test_grams:
            sim = jaccard(g, tg)
            if sim >= NEAR_DUP_THRESHOLD:
                leaks.append((sim, te["id"], tr["id"], te["text"], tr["text"]))
    if leaks:
        for sim, te_id, tr_id, te_t, tr_t in sorted(leaks, reverse=True):
            print(f"  {sim:.2f}  {te_id} {te_t!r}  ~  {tr_id} {tr_t!r}")
        sys.exit(f"{len(leaks)} train examples are near-duplicates of test examples; rewrite them.")

    random.Random(13).shuffle(train)
    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "test.jsonl", test)

    digest = sha256(OUT / "test.jsonl")
    if hash_file.exists() and hash_file.read_text().split()[0] != digest:
        print("WARNING: test.jsonl differs from the frozen hash. Only re-freeze BEFORE any training run.")
    hash_file.write_text(f"{digest}  test.jsonl\n")

    review = OUT / "review" / "test_review.csv"
    review.parent.mkdir(exist_ok=True)
    with review.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "style", "text", "label", "ok (y/n)", "fix / note"])
        for row in test:
            w.writerow([row["id"], row["style"], row["text"], json.dumps(row["label"], ensure_ascii=False), "", ""])

    # summary table
    print(f"train={len(train)}  test={len(test)}  sha256(test)={digest[:12]}…")
    header = f"{'intent':<14}" + "".join(f"{s:>16}" for s in STYLES)
    for name, rows in (("TRAIN", train), ("TEST", test)):
        c = collections.Counter((r["label"]["intent"], r["style"]) for r in rows)
        print(f"\n{name}\n{header}")
        for intent in ACTIONS:
            print(f"{intent:<14}" + "".join(f"{c[(intent, s)]:>16}" for s in STYLES))


if __name__ == "__main__":
    main()
