"""Upload the LoRA adapter (+ a model card with your real numbers) to the Hugging Face Hub.

    huggingface-cli login            # or set HF_TOKEN
    python scripts/push_to_hub.py --adapter outputs/qwen3-1.7b-lora --repo <your-hf-username>/qwen3-1.7b-id-ms-assistant-lora

Run this only after you've looked at results/results.md: the card quotes it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
base_model: {base}
library_name: peft
license: apache-2.0
language: [id, ms, en]
tags: [lora, function-calling, intent-classification, slot-filling, indonesian, malay, code-switching]
---

# {name}

LoRA adapter for `{base}` that maps colloquial Indonesian, Malay and Indonesian-English
code-switched commands to structured assistant actions (flat JSON tool calls), e.g.

```
bangunin gw jam 6 besok ya  ->  {{"intent": "set_alarm", "time": "06:00", "date": "tomorrow"}}
```

8 actions: set_alarm, set_timer, set_reminder, send_message, make_call, get_weather, play_music, navigate.
Trained on {n_train} examples for {epochs} epochs (rank {rank}, alpha {alpha}).
Training data was drafted with an LLM (Claude) and reviewed by hand; see the [GitHub repo](https://github.com/vvzzen/id-ms-assistant-lora) for details.

## Results (100-example held-out test set)

{results}

## Use

Prompt with the system prompt from [`src/prompting.py`](https://github.com/vvzzen/id-ms-assistant-lora/blob/main/src/prompting.py) (zero-shot), greedy decoding.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{base}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}"), "{repo}")
```

Limitations: 8 actions only, no "none of the above" class, relative dates only, small test set
(100 examples, 25 per style), so differences of a few points are within noise.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--repo", required=True, help="e.g. username/qwen3-1.7b-id-ms-assistant-lora")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    meta = json.loads(Path(args.adapter, "training_meta.json").read_text())
    results_md = (ROOT / "results" / "results.md")
    results = results_md.read_text().split("## Valid JSON by")[0].replace("# Results", "").strip() if results_md.exists() else "(see repo)"
    card = CARD.format(
        base=meta["base_model"], name=args.repo.split("/")[-1], repo=args.repo, n_train=meta["train_examples"],
        epochs=meta["epochs"], rank=meta["rank"], alpha=meta["alpha"], results=results,
    )
    Path(args.adapter, "README.md").write_text(card)

    api = HfApi()
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(folder_path=args.adapter, repo_id=args.repo, ignore_patterns=["checkpoint-*", "*.pt"])
    print(f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
