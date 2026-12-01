# Colloquial Indonesian & Malay → assistant actions (LoRA fine-tune)

A small open model (Qwen3-1.7B) fine-tuned with LoRA to turn casual commands in **formal Indonesian, Jakarta slang,
Malay and Indonesian-English code-switching** into structured assistant actions (flat JSON tool calls):

```
bangunin gw jam 6 besok ya                    -> {"intent": "set_alarm", "time": "06:00", "date": "tomorrow"}
wa nyokap gw dong, bilang gw pulang telat     -> {"intent": "send_message", "recipient": "nyokap", "message": "gw pulang telat", "app": "whatsapp"}
Navigasi ke KLIA, saya memandu.               -> {"intent": "navigate", "destination": "KLIA", "mode": "driving"}
```

## Results

> **Not run yet.** Fill this in from `results/results.md` after running `notebooks/colab_pipeline.ipynb` on a T4.

| Model | Valid JSON | Action acc. | Slot acc. | Exact match |
|---|---|---|---|---|
| Qwen3-1.7B, zero-shot | – | – | – | – |
| Qwen3-1.7B, 8-shot | – | – | – | – |
| Qwen3-1.7B + LoRA, zero-shot | – | – | – | – |

By language style (exact match):

| Model | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| Qwen3-1.7B, 8-shot | – | – | – | – |
| Qwen3-1.7B + LoRA | – | – | – | – |

Training: – minutes on a Colab T4. Error analysis: [`results/error_analysis.md`](results/error_analysis.md).

## Actions

| Action | Slots (`?` = optional) |
|---|---|
| `set_alarm` | `time` (HH:MM), `date?`, `label?` |
| `set_timer` | `duration_seconds` (int), `label?` |
| `set_reminder` | `task`, `time?`, `date?` |
| `send_message` | `recipient`, `message`, `app?` (whatsapp, telegram, sms, line) |
| `make_call` | `contact`, `call_type?` (voice, video) |
| `get_weather` | `location?`, `date?` |
| `play_music` | `query` |
| `navigate` | `destination`, `mode?` (driving, motorcycle, walking, transit) |

`date` is relative: `today`, `tomorrow`, `day_after_tomorrow` or a weekday. Slots the user didn't mention are omitted.
The full labeling rules (e.g. `setengah 8` = 07:30, `ntar` alone sets no date, possessives like *gw* are dropped from names)
live in the system prompt in [`src/prompting.py`](src/prompting.py); schemas are in [`src/schema.py`](src/schema.py).

## Data

| Split | Formal Indonesian | Jakarta slang | Malay | Code-switch | Total |
|---|---|---|---|---|---|
| train | 100 | 100 | 100 | 100 | 400 |
| test | 25 | 25 | 25 | 25 | 100 |

Every action appears in every style (12–13 per action per style in train, 3–4 in test).

- **Source.** All 500 examples were drafted by an LLM (Claude, by Anthropic) and then reviewed by hand.
  The 100 test examples were each checked individually (see `data/review/test_review.csv`).
  <!-- TODO: only keep this sentence once you have actually reviewed all 100 rows. -->
  Check that the terms for the model you used to generate data allow training on its outputs.
- **Frozen test set.** `data/test.jsonl` was fixed before any training; its SHA-256 is in `data/test.sha256`, and
  `python scripts/build_data.py --check` fails if it changes. The training script refuses to run if a test sentence is
  in the training data, and the build script rejects train sentences that are near-duplicates of test sentences
  (character-trigram Jaccard ≥ 0.75).
- **Editing.** Data lives in human-editable files under `data/raw/{train,test}/<style>.txt`, one example per line:
  `command => intent | slot=value | slot=value`. Run `python scripts/build_data.py` to validate and rebuild.

## Method

- **Base model:** `Qwen/Qwen3-1.7B` with thinking mode off. Any chat model can be swapped in with `--model`.
- **Baselines:** the base model with the same system prompt, zero-shot and 8-shot (one train example per action).
- **Fine-tune:** LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; 3 epochs, lr 2e-4 cosine, effective batch 16,
  fp16 on a T4; loss on the JSON completion only (TRL `SFTTrainer`, prompt/completion format).
  Hyperparameters were set up front and not tuned on the test set.
- **Decoding:** greedy, max 128 new tokens. The fine-tuned model is evaluated zero-shot.

### Metrics

- **Valid JSON:** the output contains a parseable JSON object with an `intent` key (also reported: *strict JSON*, where the whole output is the object).
- **Action accuracy:** the predicted `intent` is right.
- **Slot accuracy:** share of gold slots predicted correctly. Structured slots (time, date, duration, enums) need an exact
  match after normalisation; free-text slots (message, task, recipient, …) need token-level F1 ≥ 0.8.
- **Exact match:** right action, every slot right, no extra slots.

All metrics are reported overall, per language style, and per action. With 25 test examples per style, one example is 4 points,
so small differences are noise.

## Reproduce

On Colab (T4): open `notebooks/colab_pipeline.ipynb`, set `REPO_URL`, run all. Or locally with a CUDA GPU:

```bash
pip install torch -r requirements.txt
python scripts/build_data.py --check && python -m pytest -q tests
python scripts/predict.py --shots 0 --out results/baseline_0shot.jsonl
python scripts/predict.py --shots 8 --out results/baseline_8shot.jsonl
python scripts/train_lora.py --out outputs/qwen3-1.7b-lora
python scripts/predict.py --adapter outputs/qwen3-1.7b-lora --out results/finetuned.jsonl
python scripts/evaluate.py baseline_0shot=results/baseline_0shot.jsonl baseline_8shot=results/baseline_8shot.jsonl finetuned=results/finetuned.jsonl
python scripts/error_analysis.py results/finetuned.jsonl --baseline results/baseline_8shot.jsonl
```

## Layout

```
data/raw/{train,test}/*.txt   hand-editable examples (source of truth)
data/{train,test}.jsonl       built by scripts/build_data.py
data/review/test_review.csv   test-set QC sheet
src/schema.py                 actions, slot types, validation, normalisation
src/prompting.py              system prompt + labeling rules, few-shot selection
src/metrics.py                output parsing and scoring
scripts/                      build_data, predict, train_lora, evaluate, error_analysis, push_to_hub, make_notebook
notebooks/colab_pipeline.ipynb
tests/                        unit tests for parsing and scoring
```

## Limitations

- 8 actions only, and no "none of these" class, so the model always picks an action.
- Dates are relative (no calendar dates); reminders take clock times, not "in 30 minutes".
- 100-example test set written in the same process as the training data, so it measures in-distribution generalisation
  more than robustness to real user traffic.
- Malay is Malaysian Malay; other varieties (Brunei, Singapore) and regional Indonesian languages are not covered.
