"""Build the v2 training and dev sets on top of the frozen v1 data.

    python v2/scripts/build_v2.py

v2 train = v1 train (data/train.jsonl, unchanged) + v2/data/raw/train_extra/*.txt
           + v2/data/raw/train_extra2/*.txt (round 2: setengah N, compound durations)
v2 dev   = v2/data/raw/dev/*.txt  (used to choose settings; never trained on)
test     = data/test.jsonl, frozen v1 test set; this script only checks its hash.

Leakage guards: no exact duplicates anywhere, no new example within the v1
near-duplicate threshold of a test example, and no dev example near a train example.
The closest pairs are printed so a person can eyeball them.
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
ROOT = V2.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_data import NEAR_DUP_THRESHOLD, jaccard, parse_line, sha256, trigrams, write_jsonl  # noqa: E402
from src.schema import ACTIONS, STYLES, normalize_text  # noqa: E402

STYLE_CODES = {"formal_id": "fid", "jakarta_slang": "jkt", "malay": "msa", "code_switch": "cs"}
REPORT_FROM = 0.5  # print pairs at or above this similarity for a manual look


def load(split_dir: Path, prefix: str) -> list[dict]:
    rows = []
    for style in STYLES:
        path = split_dir / f"{style}.txt"
        n_ok = 0
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = parse_line(line, f"{path.relative_to(ROOT)}:{n}")
            n_ok += 1
            rows.append({"id": f"{prefix}-{STYLE_CODES[style]}-{n_ok:03d}", "style": style, **row})
    return rows


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def closest(rows: list[dict], against: list[dict]) -> list[tuple]:
    grams = [(a, trigrams(a["text"])) for a in against]
    out = []
    for r in rows:
        g = trigrams(r["text"])
        sim, a = max(((jaccard(g, ag), a) for a, ag in grams), key=lambda x: x[0])
        out.append((sim, r, a))
    return out


def main() -> None:
    ok = (ROOT / "data" / "test.sha256").read_text().split()[0] == sha256(ROOT / "data" / "test.jsonl")
    if not ok:
        sys.exit("frozen test set hash does not match; stop")
    test = read_jsonl(ROOT / "data" / "test.jsonl")
    train_v1 = read_jsonl(ROOT / "data" / "train.jsonl")
    extra = load(V2 / "data" / "raw" / "train_extra", "v2x")
    if (V2 / "data" / "raw" / "train_extra2").exists():  # round 2, added after the first dev results
        extra += load(V2 / "data" / "raw" / "train_extra2", "v2y")
    dev = load(V2 / "data" / "raw" / "dev", "dev")

    seen: dict[str, str] = {}
    for row in test + train_v1 + extra + dev:
        key = normalize_text(row["text"])
        if key in seen:
            sys.exit(f"duplicate command: {row['id']} == {seen[key]}: {row['text']!r}")
        seen[key] = row["id"]

    failed = False
    for name, rows, against in (
        ("train_extra vs test", extra, test),
        ("dev vs test", dev, test),
        ("dev vs train (v1 + extra)", dev, train_v1 + extra),
    ):
        pairs = sorted(closest(rows, against), key=lambda x: -x[0])
        print(f"\n## {name}: max similarity {pairs[0][0]:.2f} (limit {NEAR_DUP_THRESHOLD})")
        for sim, r, a in pairs:
            if sim < REPORT_FROM:
                break
            flag = "  LEAK" if sim >= NEAR_DUP_THRESHOLD else ""
            print(f"  {sim:.2f}{flag}  {r['id']} {r['text']!r}  ~  {a['id']} {a['text']!r}")
            failed |= sim >= NEAR_DUP_THRESHOLD
    if failed:
        sys.exit("near-duplicates found; rewrite them")

    train = train_v1 + extra
    random.Random(13).shuffle(train)
    out = V2 / "data"
    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "dev.jsonl", dev)

    print(f"\ntrain={len(train)} (v1 {len(train_v1)} + extra {len(extra)})  dev={len(dev)}  test={len(test)} (hash OK)")
    header = f"{'intent':<14}" + "".join(f"{s:>15}" for s in STYLES)
    for name, rows in (("EXTRA", extra), ("DEV", dev)):
        c = collections.Counter((r["label"]["intent"], r["style"]) for r in rows)
        print(f"\n{name}\n{header}")
        for intent in ACTIONS:
            print(f"{intent:<14}" + "".join(f"{c[(intent, s)]:>15}" for s in STYLES))


if __name__ == "__main__":
    main()
