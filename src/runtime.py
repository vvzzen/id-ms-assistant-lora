"""Device / dtype selection and small IO helpers."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"


def pick_device_and_dtype():
    import torch

    if torch.cuda.is_available():
        # T4 (compute capability 7.5) has no bf16 -> fp16. Ampere+ -> bf16.
        bf16 = torch.cuda.get_device_capability()[0] >= 8  # is_bf16_supported() is True on T4 in newer torch (emulated), but training fails
        return "cuda", (torch.bfloat16 if bf16 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
