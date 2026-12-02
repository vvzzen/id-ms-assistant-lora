# Colloquial Indonesian & Malay → assistant actions (LoRA fine-tune)

Small open models (Qwen3-1.7B and LFM3-1.7B) fine-tuned with LoRA to turn casual commands in **formal Indonesian, Jakarta slang,
Malay and Indonesian-English code-switching** into structured assistant actions (flat JSON tool calls):

```
bangunin gw jam 6 besok ya                    -> {"intent": "set_alarm", "time": "06:00", "date": "tomorrow"}
wa nyokap gw dong, bilang gw pulang telat     -> {"intent": "send_message", "recipient": "nyokap", "message": "gw pulang telat", "app": "whatsapp"}
Navigasi ke KLIA, saya memandu.               -> {"intent": "navigate", "destination": "KLIA", "mode": "driving"}
```

## Results

100-example held-out test set (25 per language style). All runs use the same system prompt and greedy decoding;
fine-tuned models are evaluated zero-shot. Full tables: [`results/results.md`](results/results.md).
The Qwen3 adapter is on the Hugging Face Hub: [`vvzzen/qwen3-1.7b-id-ms-assistant-lora`](https://huggingface.co/vvzzen/qwen3-1.7b-id-ms-assistant-lora).

| Model | Valid JSON | Action acc. | Slot acc. | Exact match |
|---|---|---|---|---|
| Qwen3-1.7B, zero-shot | 100% | 96% | 65% | 41% |
| Qwen3-1.7B, 8-shot | 100% | 100% | 78% | 62% |
| **Qwen3-1.7B + LoRA** | **100%** | **100%** | **96%** | **91%** |
| LFM3-1.7B, zero-shot | 98% | 89% | 57% | 39% |
| LFM3-1.7B, 8-shot | 95% | 84% | 75% | 61% |
| LFM3-1.7B + LoRA | 100% | 99% | 91% | 85% |
| LFM3-1.7B Indonesian-distilled, zero-shot | 96% | 91% | 67% | 49% |
| LFM3-1.7B Indonesian-distilled, 8-shot | 100% | 89% | 77% | 60% |
| LFM3-1.7B Indonesian-distilled + LoRA | 100% | 99% | 94% | 89% |

Exact match by language style:

| Model | Formal Indonesian | Jakarta slang | Malay | Code-switch |
|---|---|---|---|---|
| Qwen3-1.7B, 8-shot | 64% | 56% | 64% | 64% |
| Qwen3-1.7B + LoRA | 92% | 88% | 92% | 92% |
| LFM3-1.7B, 8-shot | 76% | 36% | 68% | 64% |
| LFM3-1.7B + LoRA | 96% | 64% | 92% | 88% |
| LFM3 Indonesian-distilled, 8-shot | 60% | 48% | 68% | 64% |
| LFM3 Indonesian-distilled + LoRA | 96% | 72% | 92% | 96% |

Each LoRA run took about 8.5 minutes on a Colab L4 (bf16). One test example is 4 points within a style and 1 point
overall, so gaps of a few points are noise.

### Findings

1. **LoRA adds 24–29 points of exact match over the best few-shot baseline for every model.** Valid JSON was already
   near 100% before fine-tuning; the gain is in getting the details right (slot accuracy 75–78% → 91–96%).
2. **Jakarta slang is the hardest style and separates the models.** After fine-tuning, all three reach roughly 90% or more on formal
   Indonesian, Malay and code-switching, but on slang Qwen3 reaches 88% against 64% for LFM3.
3. **Extra Indonesian pre-training helped slang a little, not Malay.** The Indonesian-distilled LFM3 moved slang from
   64% to 72% (two examples) and left Malay unchanged at 92%.
4. **Indonesian time expressions fail in every model, even after fine-tuning.** *"setengah 5"* means 04:30 (half an
   hour *before* 5), but all three models answer 05:30, reading it like English "half past". *"sejam setengah"* (an hour
   and a half) comes out as 1800 or 3600 seconds instead of 5400. These are grammar, not vocabulary, and would need
   targeted training examples.
5. **LFM3 misses slang cues Qwen3 handles:** *naik motor* → `driving` instead of `motorcycle`, *ntar malem jam 9* →
   09:00 instead of 21:00, *wa nyokap* without detecting WhatsApp, and *kirimin pesen* ("send a message") classified as a
   reminder.
6. **One labeling rule is debatable.** For *"ujan gak ya ntar sore?"* my rule ("ntar" alone sets no date) gives no date,
   while two models answer `today`, which is a reasonable reading. Counted as an error, but it is a limitation of the
   labeling rules rather than a clear model mistake.

Per-model error analyses: [Qwen3](results/error_analysis_qwen3.md), [LFM3](results/error_analysis_lfm3.md),
[LFM3 Indonesian-distilled](results/error_analysis_lfm3-id-distill.md).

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
- **Frozen test set.** `data/test.jsonl` was fixed before any training; its SHA-256 is in `data/test.sha256`, and
  `python scripts/build_data.py --check` fails if it changes. The training script refuses to run if a test sentence is
  in the training data, and the build script rejects train sentences that are near-duplicates of test sentences
  (character-trigram Jaccard ≥ 0.75).
- **Editing.** Data lives in human-editable files under `data/raw/{train,test}/<style>.txt`, one example per line:
  `command => intent | slot=value | slot=value`. Run `python scripts/build_data.py` to validate and rebuild.

## Method

- **Models:**
  - [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0), thinking mode off.
  - [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) (LFM Open License v1.0), thinking mode off.
  - [`s3t4/LFM3-1.7B-Gemma-4-12B-Distill-Indonesian`](https://huggingface.co/s3t4/LFM3-1.7B-Gemma-4-12B-Distill-Indonesian),
    a community LFM3 further trained on Indonesian by distillation from Gemma 4 12B, pinned to revision `1b3369cb`.
    Its own benchmark claims are the uploader's, not verified here.
- **Baselines:** each base model with the same system prompt, zero-shot and 8-shot (one train example per action).
- **Fine-tune:** LoRA rank 16, alpha 32, dropout 0.05 on all linear layers; 3 epochs, lr 2e-4 cosine, batch 8 × grad-accum 2
  (effective 16), bf16 on a Colab L4; loss on the JSON completion only (TRL `SFTTrainer`, prompt/completion format).
  Same hyperparameters for every model, set up front and not tuned on the test set.
- **Decoding:** greedy, max 128 new tokens. LFM3's remote modeling code produces garbage with the KV cache under
  transformers 5.24, so LFM3 runs decode with `--no-cache`. With greedy decoding this should only change speed, not the answers.

### Metrics

- **Valid JSON:** the output contains a parseable JSON object with an `intent` key (also reported: *strict JSON*, where the whole output is the object).
- **Action accuracy:** the predicted `intent` is right.
- **Slot accuracy:** share of gold slots predicted correctly. Structured slots (time, date, duration, enums) need an exact
  match after normalisation; free-text slots (message, task, recipient, …) need token-level F1 ≥ 0.8.
- **Exact match:** right action, every slot right, no extra slots.

All metrics are reported overall, per language style, and per action. With 25 test examples per style, one example is 4 points,
so small differences are noise.

## Reproduce

On Colab (T4 or L4): open `notebooks/colab_pipeline.ipynb` and run all. Or locally with a CUDA GPU:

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

For LFM3, add `--trust-remote-code --no-cache` to every `predict.py` call and `--trust-remote-code` to `train_lora.py`,
for example `--model LiquidAI/LFM3-1.7B`. For the distilled model also pass
`--revision 1b3369cb0638a44dc2b08a01e3864dfbbf47e2c5`.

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
- The labeling rules make a few judgment calls (e.g. *ntar* alone sets no date) that a model can reasonably disagree with.
- Malay is Malaysian Malay; other varieties (Brunei, Singapore) and regional Indonesian languages are not covered.
