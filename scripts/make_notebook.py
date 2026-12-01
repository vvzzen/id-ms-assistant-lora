"""Generate notebooks/colab_pipeline.ipynb (keeps the notebook diff-able as Python)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("md", """# Colloquial Indonesian / Malay → assistant actions (LoRA)

Runs the whole pipeline on a free Colab **T4**: baseline → LoRA fine-tune → evaluation → error analysis → Hub upload.

**Runtime → Change runtime type → T4 GPU** before you start. Expected time: ~10 min setup and baselines, ~15–25 min training, ~5 min evaluation."""),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    ("md", "## 1. Get the code\nPush this repo to GitHub first, then set `REPO_URL`. (Or upload a zip of the project and unzip it to `/content/project`.)"),
    ("code", """REPO_URL = "https://github.com/<your-username>/<your-repo>.git"  # <- edit
MODEL = "Qwen/Qwen3-1.7B"   # any small chat model works, e.g. "google/gemma-3-1b-it"
RUN = "qwen3-1.7b"

import os
if not os.path.exists("/content/project"):
    !git clone -q {REPO_URL} /content/project
%cd /content/project"""),
    ("code", "!pip install -q -r requirements.txt"),
    ("md", "## 2. Check the data\nThe test set is frozen: this fails if `data/test.jsonl` changed after its hash was recorded."),
    ("code", "!python scripts/build_data.py --check\n!python -m pytest -q tests"),
    ("md", "## 3. Baselines (base model, no fine-tuning)\nSame system prompt as the fine-tuned model. The 8-shot run adds one train example per action."),
    ("code", """!python scripts/predict.py --model {MODEL} --shots 0 --out results/baseline_0shot.jsonl
!python scripts/predict.py --model {MODEL} --shots 8 --out results/baseline_8shot.jsonl"""),
    ("md", "## 4. LoRA fine-tune\nRank 16, alpha 32, all linear layers, 3 epochs, lr 2e-4, effective batch 16. Hyperparameters are fixed up front, not tuned on the test set."),
    ("code", "!python scripts/train_lora.py --model {MODEL} --epochs 3 --rank 16 --out outputs/{RUN}-lora"),
    ("md", "## 5. Evaluate"),
    ("code", """!python scripts/predict.py --model {MODEL} --adapter outputs/{RUN}-lora --out results/finetuned.jsonl
!python scripts/evaluate.py baseline_0shot=results/baseline_0shot.jsonl baseline_8shot=results/baseline_8shot.jsonl finetuned=results/finetuned.jsonl"""),
    ("code", "from IPython.display import Markdown\nMarkdown(open('results/results.md').read())"),
    ("md", "## 6. Error analysis\nRead every failing example, especially Jakarta slang and Malay."),
    ("code", """!python scripts/error_analysis.py results/finetuned.jsonl --baseline results/baseline_8shot.jsonl
Markdown(open('results/error_analysis.md').read())"""),
    ("md", "## 7. Keep the results\nColab wipes the VM. Download the results (commit them to the repo), and optionally save the adapter to Drive."),
    ("code", """!cp outputs/{RUN}-lora/training_meta.json results/training_meta.json
!zip -qr results.zip results outputs/{RUN}-lora -x "*/checkpoint-*"
from google.colab import files
files.download("results.zip")"""),
    ("md", "## 8. (Optional) Push the adapter to the Hugging Face Hub"),
    ("code", """from huggingface_hub import notebook_login
notebook_login()"""),
    ("code", """HF_REPO = "<your-hf-username>/qwen3-1.7b-id-ms-assistant-lora"  # <- edit
!python scripts/push_to_hub.py --adapter outputs/{RUN}-lora --repo {HF_REPO}"""),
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
out = ROOT / "notebooks" / "colab_pipeline.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out}")
