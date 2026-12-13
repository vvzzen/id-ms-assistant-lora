# v2: targeted data for times and durations

Goal: at least 95% exact match at bf16 and at least 85% after quantization, on the same frozen 100-example test set
as v1 (`data/test.jsonl`, hash in `data/test.sha256`). The v1 code, data and results in the rest of this repo are unchanged.

## Why these changes

v1 (Qwen3-1.7B + LoRA) scored 91% exact match. Of its 9 failures:

- **4 were time or duration arithmetic the training data never covered.** v1 train has *setengah jam* (30 min) but no
  *sejam setengah* / *satu jam setengah* (1.5 h), so the model read 1.5 h as 30 min. It has only 6 examples of
  Indonesian *setengah N* = (N−1):30, and some *jam 7 malam* → 07:00 errors.
- **4 were labeling conventions:** a part of day with no clock time (*ntar sore*, *in the afternoon*) turned into a
  date or time slot, a dropped label, and a purpose phrase kept in a music query.
- The system prompt already states *sejam setengah = 5400*, and training loss reached ~0.002, so the gap is data
  coverage rather than instructions or hyperparameters.

## What v2 adds

- `data/raw/train_extra/`: 119 new training examples on those classes: *setengah N*, Malay *pukul N setengah*
  (hour first, unlike Indonesian), part of day → 24 h, *X jam setengah* / *seperempat* / *suku* durations,
  part of day with no clock time, and purpose phrases kept out of `query`. Plus a few of every other action so the
  mix doesn't drift. v2 train = v1 train (400) + these = 519.
- `data/raw/dev/`: a new 60-example dev set (15 per style, all 8 actions) for choosing settings. It is never trained on.
- `scripts/build_v2.py`: builds both, checks the frozen test hash, and fails on exact or near-duplicates
  (trigram Jaccard ≥ 0.75, same rule as v1) between new data and the test set, and between dev and train.
  It prints every pair above 0.5 so they can be checked by eye. Current maximum vs test: 0.53.
- `notebooks/v2_pipeline.ipynb`: Colab T4. Part A runs the dev set only (v1 adapter, then v2 data over 3 seeds
  and a small grid of epochs and rank). Part B scores the chosen setting on the test set once, over 3 seeds.

## Dev-set results, round 1 (60 examples)

| Run | Exact match |
|---|---|
| v1 adapter | 60% |
| v2 data, 3 epochs, rank 16, seeds 42 / 43 / 44 | 80% / 80% / 78% |
| v2 data, 2 epochs, rank 16 | 67% |
| v2 data, 4 epochs, rank 16 | 87% |
| v2 data, 3 epochs, rank 32 | 88% |

Seeds move the score about 2 points; more epochs or a higher rank move it 7 to 20, so longer or wider training is a
real gain. Durations like *sejam setengah* are fixed. Indonesian *setengah N* still fails in every run (*setengah
sebelas malam* → 21:30, *setengah 9* → 07:30), as do compound durations (*1 jam 20 menit*, *2 jam seperempat*).

## Round 2

`data/raw/train_extra2/`: 48 more examples for *setengah N* across hours and parts of day, Malay *pukul N setengah*,
and compound durations. Quantities that appear in the dev set were avoided so the dev score stays a fair check.
v2 train is now 567 examples. Notebook section A3 trains epochs 4, rank 32 over 3 seeds.

Training note: newer Colab PyTorch reports bf16 as supported on the T4, but training then crashes, so
`src/runtime.py` now picks bf16 only on GPUs with compute capability 8.0 or higher (fp16 on the T4, as in v1).

## Honesty notes

- The error classes were found by reading v1's **test** failures. The new examples were written from the classes,
  not from the test sentences, and the near-duplicate check enforces that. The v2 test score is still somewhat
  optimistic for that reason, and the dev set is the fairer check.
- With 100 test items, 1 item = 1 point, and seeds alone move the score by a point or two. Results are reported as
  the mean and range over 3 seeds.
- Like v1, the new examples were drafted with Claude and checked by hand (`data/review_v2.csv`).
