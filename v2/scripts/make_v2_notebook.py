"""Generate v2/notebooks/v2_pipeline.ipynb (kept as Python so the notebook diffs cleanly).

Part A picks settings on the DEV set only. Part B touches the frozen test set once,
with the setting chosen in Part A, over 3 seeds.
"""

import json
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]

CELLS = [
    ("md", """# v2: targeted data for times and durations

**Runtime → Change runtime type → T4 GPU.** Each training run takes about 11 min on a T4.

- **Part A (dev set only):** the v1 adapter vs v2 data, 3 seeds, plus a small grid. Pick a setting from the dev numbers.
- **Part B (frozen test set, run once):** the chosen setting, 3 seeds.

Adapters and predictions are copied to Google Drive (`MyDrive/id-ms-v2/`) after every run, so a Colab disconnect loses at most one run."""),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    ("code", """REPO_URL = "https://github.com/vvzzen/id-ms-assistant-lora.git"
MODEL = "Qwen/Qwen3-1.7B"
V1_ADAPTER = "vvzzen/qwen3-1.7b-id-ms-assistant-lora"

import os
if not os.path.exists("/content/project"):
    !git clone -q {REPO_URL} /content/project
%cd /content/project
!git log --oneline -1
!pip install -q -r requirements.txt"""),
    ("code", """from google.colab import drive
drive.mount("/content/drive")
SAVE = "/content/drive/MyDrive/id-ms-v2"
os.makedirs(SAVE, exist_ok=True)"""),
    ("md", "## Checks\nThe frozen v1 test set must be unchanged, and the v2 data must rebuild with no near-duplicates of it."),
    ("code", "!python scripts/build_data.py --check\n!python v2/scripts/build_v2.py | tail -3\n!python -m pytest -q tests"),
    ("md", "## Part A. Dev set only\n### A1. v1 adapter on the dev set (the number to beat)"),
    ("code", """!mkdir -p v2/results/dev
!python scripts/predict.py --model {MODEL} --adapter {V1_ADAPTER} --data v2/data/dev.jsonl --out v2/results/dev/v1_adapter.jsonl
!cp v2/results/dev/v1_adapter.jsonl {SAVE}/"""),
    ("md", """### A2. v2 data: same settings as v1 over 3 seeds, then a small grid
Each run: train → predict on dev → copy to Drive. A run already in Drive is skipped, so after a disconnect you can just rerun this cell."""),
    ("code", """RUNS = [  # (name, epochs, rank, seed)
    ("e3_r16_s42", 3, 16, 42),
    ("e3_r16_s43", 3, 16, 43),
    ("e3_r16_s44", 3, 16, 44),
    ("e2_r16_s42", 2, 16, 42),
    ("e4_r16_s42", 4, 16, 42),
    ("e3_r32_s42", 3, 32, 42),
]
import shutil
for name, ep, rank, seed in RUNS:
    if os.path.exists(f"{SAVE}/{name}/dev.jsonl"):
        print("skip", name); continue
    out = f"outputs/v2-{name}"
    !python scripts/train_lora.py --model {MODEL} --train v2/data/train.jsonl --epochs {ep} --rank {rank} --alpha {2*rank} --batch-size 8 --grad-accum 2 --seed {seed} --out {out}
    !python scripts/predict.py --model {MODEL} --adapter {out} --data v2/data/dev.jsonl --out {out}/dev.jsonl
    shutil.copytree(out, f"{SAVE}/{name}", dirs_exist_ok=True)"""),
    ("code", """import glob
runs = ["v1_adapter=" + f"{SAVE}/v1_adapter.jsonl"] + [f"{n}={SAVE}/{n}/dev.jsonl" for n, *_ in RUNS if os.path.exists(f"{SAVE}/{n}/dev.jsonl")]
!python scripts/evaluate.py {" ".join(runs)} --out-dir v2/results/dev
!cp -r v2/results/dev {SAVE}/dev_results
from IPython.display import Markdown
Markdown(open("v2/results/dev/results.md").read())"""),
    ("md", """### A3. Round 2 data (setengah N, compound durations): epochs 4, rank 32, 3 seeds
Added after A2's dev results showed *setengah N* and mixed durations still failing. Rebuilds the data first."""),
    ("code", """!python v2/scripts/build_v2.py | tail -1
RUNS2 = [("r2_e4_r32_s42", 4, 32, 42), ("r2_e4_r32_s43", 4, 32, 43), ("r2_e4_r32_s44", 4, 32, 44)]
for name, ep, rank, seed in RUNS2:
    if os.path.exists(f"{SAVE}/{name}/dev.jsonl"):
        print("skip", name); continue
    out = f"outputs/v2-{name}"
    !python scripts/train_lora.py --model {MODEL} --train v2/data/train.jsonl --epochs {ep} --rank {rank} --alpha {2*rank} --batch-size 8 --grad-accum 2 --seed {seed} --out {out}
    !python scripts/predict.py --model {MODEL} --adapter {out} --data v2/data/dev.jsonl --out {out}/dev.jsonl
    shutil.copytree(out, f"{SAVE}/{name}", dirs_exist_ok=True)
runs = ["v1_adapter=" + f"{SAVE}/v1_adapter.jsonl"] + [f"{n}={SAVE}/{n}/dev.jsonl" for n, *_ in RUNS + RUNS2 if os.path.exists(f"{SAVE}/{n}/dev.jsonl")]
!python scripts/evaluate.py {" ".join(runs)} --out-dir v2/results/dev
!cp -r v2/results/dev {SAVE}/dev_results
print(open("v2/results/dev/results.md").read().split("## Valid JSON")[0])"""),
    ("md", """## Part B. Frozen test set (run once, after choosing in Part A)
Set `CHOSEN` to a setting from Part A. Its 3 seeds are scored on the test set; report the mean and the spread, not the best seed."""),
    ("code", """CHOSEN = ("r2_", 4, 32)   # (data round prefix, epochs, rank) <- set from the dev results
prefix, ep, rank = CHOSEN
names = []
for seed in (42, 43, 44):
    name = f"{prefix}e{ep}_r{rank}_s{seed}"
    src = f"{SAVE}/{name}"
    if not os.path.exists(f"{src}/adapter_model.safetensors"):
        !python scripts/train_lora.py --model {MODEL} --train v2/data/train.jsonl --epochs {ep} --rank {rank} --alpha {2*rank} --batch-size 8 --grad-accum 2 --seed {seed} --out {src}
    !python scripts/predict.py --model {MODEL} --adapter {src} --out {src}/test.jsonl
    names.append(f"{name}={src}/test.jsonl")
!mkdir -p v2/results/test
!python scripts/evaluate.py {" ".join(names)} --out-dir v2/results/test
!cp -r v2/results/test {SAVE}/test_results
print(open("v2/results/test/results.md").read())"""),
    ("code", """!zip -qr v2_results.zip v2/results
from google.colab import files
files.download("v2_results.zip")"""),
]


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "cells": [cell(k, s) for k, s in CELLS],
}
out = V2 / "notebooks" / "v2_pipeline.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out}")
