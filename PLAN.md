# Project plan & checklist

Goal: one day, one repo, real numbers. A LoRA fine-tune that maps colloquial Indonesian / Malay / code-switched
commands to JSON tool calls, with an honest baseline, per-style results and an error analysis.

## Done (setup, already in this repo)

- [x] 8 actions and their JSON formats (`src/schema.py`), labeling rules in the system prompt (`src/prompting.py`)
- [x] 400 train + 100 test examples, 4 styles × 8 actions, validated, de-duplicated, leakage-checked (`data/`)
- [x] Test set frozen with a SHA-256 hash (`data/test.sha256`)
- [x] Baseline / training / prediction / evaluation / error-analysis / Hub-upload scripts
- [x] Colab notebook that runs everything (`notebooks/colab_pipeline.ipynb`)
- [x] Unit tests for the scorer; full pipeline smoke-tested locally on Qwen3-0.6B (4 training steps, so no real numbers)

## Your day

| Time | Step | Done when |
|---|---|---|
| 1.5 h | **QC the test set.** Open `data/review/test_review.csv`, read all 100 rows, mark each y/n. Fix wrong labels in `data/raw/test/*.txt` (not the CSV), then run `python scripts/build_data.py`. Do this **before any training**; the build re-freezes the hash. | every row marked y |
| 0.5 h | **Skim the training data** (`data/raw/train/*.txt`), especially slang and Malay. Fix anything unnatural. Rebuild. | `build_data.py` passes |
| 0.25 h | **Check the data terms.** The examples were drafted by Claude. Read the terms that apply to your Anthropic account on using outputs to train models and decide whether you're comfortable; if not, rewrite the training examples yourself. Keep the disclosure in the README either way. | decision made |
| 0.25 h | **Push to GitHub** (public, so Colab can clone it). | repo URL |
| 1 h | **Colab: baselines.** Open the notebook, T4 runtime, set `REPO_URL`, run sections 1–3. | `results/baseline_*.jsonl` |
| 0.5 h | **Colab: LoRA training** (section 4), ~15–25 min. | adapter in `outputs/` |
| 0.5 h | **Colab: evaluate** (section 5), download `results.zip` (section 7), commit `results/` to the repo. | `results/results.md` |
| 1.5 h | **Error analysis.** Read `results/error_analysis.md`. Write 3–5 findings in the README: which slang/Malay forms still fail (time words like *setengah*, *suku*, *petang*? kinship terms? English-Malay mixes?) and why. | README section written |
| 0.5 h | **README results tables** from `results/results.md`; push the adapter to the Hub (section 8). | Hub link in README |
| 0.25 h | **CV bullet** with your real numbers (below). | done |

## Rules to keep it honest

- Never edit the test set after the first training run. If you must, say so in the README and re-run everything.
- Report the baselines (0-shot and 8-shot) next to the fine-tuned model.
- Don't tune hyperparameters on the test set. If you want to tune, carve a validation split out of `train.jsonl`.
- With 25 examples per style, 1 example = 4 points. Don't over-read small gaps.

## CV bullet (fill in after the run)

> Fine-tuned Qwen3-1.7B with LoRA to map colloquial Indonesian, Malay and code-switched commands to structured tool calls
> across 8 assistant actions, raising exact-match accuracy from **X%** (8-shot baseline) to **Y%** and valid-JSON rate from
> **A%** to **B%** on a hand-checked 100-example test set; built the 500-example dataset, evaluation harness and
> per-dialect error analysis. [github link]

Pick whichever headline metric moved most honestly (action accuracy, slot accuracy or exact match) and keep the baseline in the sentence.

## If you have time left

- Add a `none` / out-of-scope class (e.g. small talk) so the model can refuse.
- Try Gemma 3 1B (`--model google/gemma-3-1b-it`) and compare.
- Add 50 harder slang examples (*gue mau*, *otw*, abbreviations like *bsk*, *jm*), retrain, see which errors move.
