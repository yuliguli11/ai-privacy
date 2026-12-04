# Dotlet on CroissantLLM: copyright-trap validation

**Question.** How well does Dotlet's `mia` test tell planted text from never-planted text, on a model whose training data is known?

**Ground truth.** Meeus et al. (ICML 2024, *Copyright Traps for Large Language Models*) planted synthetic "trap" sequences in the training data of CroissantLLM, a 1.3B-parameter model trained on 3 trillion tokens. Twins made the same way were not planted. The traps come in nine settings: 25, 50 or 100 tokens long, each seen 10, 100 or 1,000 times in training. Each setting has 500 planted and 500 never-planted traps.

**Headline.**

1. **One trap at a time, Dotlet cannot tell planted from never-planted at a false-alarm rate a publisher would accept.** At 1% false alarms it catches about 1% of planted traps in every setting, which is chance.
2. **Collections help, but only for heavily repeated traps.**
   - With 100 planted traps of 100 tokens, each seen 1,000 times, Dotlet gives a STRONG verdict in **40 of 100** collections.
   - Every setting with 10 or 100 repetitions is flagged about as often as never-planted collections are.
3. **False alarms are under control.** Of 900 never-planted collections, **3 were flagged STRONG** (0.3%; STRONG is designed to stay under 1%).

## What was run

- **Model:** `croissantllm/CroissantLLMBase`, revision `47baabdf7ed66de1d33e159e62a5aa947c7e2553`, on CPU.
- **Traps:** `imperial-cpg/copyright-traps`, revision `487062f5e7d5f6dd122957583433491e9fcc8d2d`: 9 settings × 1,000 traps.
- **Calibration and control traps:** `imperial-cpg/copyright-traps-extra-non-members`, revision `23003a705a277a66d340c4e881cc4f90b6f4c2e4`. A seeded sample of 2,000 per length, none of them in the test set. One text that matched a test trap once spacing is ignored was dropped.
- **Dotlet:** commit `7dff85bfcc9c78b6c40192361cad6278a055a0a5`, called unchanged through `../dotlet_adapter.py`:
  - **Scores:** its own model scoring and scores, Min-K% (primary, k = 20%), loss and zlib.
  - **Verdict:** its own `mia.analyze` and `stats.compare`, at its defaults (α = 0.05, 10,000 permutations, 2,000 bootstraps).
  - **Re-implementation check:** an independent re-implementation of the three scores agrees exactly (maximum difference 0.0).
- **Flag rule:** a collection counts as flagged only on Dotlet's STRONG verdict for Min-K%: p < 0.01, with the AUC interval above 0.5.
- **Seed:** 20261204.
- **Software:** Python 3.13.18, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, torch 2.15.0+cpu, transformers 5.25.1, huggingface_hub 2.5.0, pandas 3.1.2, pyarrow 26.0.1.
- **Nothing was tuned.** Every setting comes from `config.json` or from Dotlet's defaults. Thresholds were set only on the separate calibration traps, never on the traps reported.

**Access level assumed:** gray-box. The test needs the model's probability for each token, so it applies only to models you can run yourself or whose provider returns token probabilities. The blind baseline needs no model access at all.

## 1. One trap at a time

- **AUC:** planted vs never-planted test traps; 0.5 is chance, with 95% bootstrap intervals in brackets.
- **TPR:** the share of planted traps caught at a fixed false-alarm rate. The threshold comes from the 2,000 calibration traps; the realised false-alarm rate on the 500 test traps is in brackets.
- **Blind baseline:** a bag-of-words classifier that never sees the model. It is scored out-of-fold, with thresholds set on half of the test never-planted traps, because it can only score its own split.

| Setting | Method | AUC | TPR at 1% FPR | TPR at 0.1% FPR | Paper's AUC |
|---|---|---|---|---|---|
| 25 tok ×10 | Min-K% | 0.518 [0.484, 0.555] | 1.0% (1.6%) | 0.2% (0.2%) | 0.515 |
| | loss | 0.517 [0.482, 0.552] | 1.6% (2.2%) | 0.2% (0.4%) | 0.508 |
| | zlib | 0.506 [0.471, 0.541] | 1.0% (1.8%) | 0.2% (0.2%) | – |
| | blind | 0.538 [0.493, 0.580] | 0.6% (0.4%) | 0.4% (0.0%) | – |
| 25 tok ×100 | Min-K% | 0.539 [0.506, 0.575] | 2.2% (1.6%) | 0.2% (0.2%) | 0.545 |
| | loss | 0.526 [0.494, 0.561] | 2.0% (2.2%) | 0.4% (0.4%) | 0.520 |
| | zlib | 0.514 [0.479, 0.549] | 2.0% (1.8%) | 0.6% (0.2%) | – |
| | blind | 0.491 [0.447, 0.531] | 1.8% (3.2%) | 0.8% (0.0%) | – |
| 25 tok ×1000 | Min-K% | 0.548 [0.513, 0.586] | 1.2% (1.6%) | 0.2% (0.2%) | 0.539 |
| | loss | 0.552 [0.517, 0.589] | 1.8% (2.2%) | 0.6% (0.4%) | 0.548 |
| | zlib | 0.528 [0.493, 0.565] | 1.2% (1.8%) | 0.6% (0.2%) | – |
| | blind | 0.523 [0.478, 0.570] | 0.8% (0.8%) | 0.8% (0.4%) | – |
| 50 tok ×10 | Min-K% | 0.517 [0.481, 0.551] | 1.6% (1.0%) | 0.0% (0.2%) | 0.543 |
| | loss | 0.508 [0.473, 0.544] | 0.8% (1.0%) | 0.2% (0.2%) | 0.505 |
| | zlib | 0.490 [0.455, 0.524] | 1.2% (0.4%) | 0.2% (0.2%) | – |
| | blind | 0.483 [0.439, 0.526] | 1.4% (1.2%) | 1.0% (1.2%) | – |
| 50 tok ×100 | Min-K% | 0.525 [0.487, 0.561] | 0.8% (1.0%) | 0.0% (0.2%) | 0.515 |
| | loss | 0.521 [0.486, 0.556] | 1.2% (1.0%) | 0.2% (0.2%) | 0.520 |
| | zlib | 0.508 [0.472, 0.545] | 0.2% (0.4%) | 0.0% (0.2%) | – |
| | blind | 0.492 [0.451, 0.535] | 0.6% (0.4%) | 0.6% (0.4%) | – |
| 50 tok ×1000 | Min-K% | 0.579 [0.542, 0.612] | 0.6% (1.0%) | 0.0% (0.2%) | 0.610 |
| | loss | 0.556 [0.520, 0.590] | 1.0% (1.0%) | 0.0% (0.2%) | 0.562 |
| | zlib | 0.525 [0.489, 0.560] | 0.6% (0.4%) | 0.0% (0.2%) | – |
| | blind | 0.513 [0.471, 0.557] | 2.6% (2.4%) | 0.8% (1.2%) | – |
| 100 tok ×10 | Min-K% | 0.513 [0.476, 0.549] | 0.6% (0.8%) | 0.0% (0.0%) | 0.502 |
| | loss | 0.521 [0.486, 0.557] | 0.4% (0.4%) | 0.0% (0.0%) | 0.529 |
| | zlib | 0.516 [0.481, 0.552] | 0.2% (0.6%) | 0.0% (0.0%) | – |
| | blind | 0.480 [0.434, 0.525] | 0.4% (1.6%) | 0.0% (0.0%) | – |
| 100 tok ×100 | Min-K% | 0.541 [0.506, 0.575] | 1.2% (0.8%) | 0.0% (0.0%) | 0.546 |
| | loss | 0.547 [0.511, 0.582] | 1.2% (0.4%) | 0.0% (0.0%) | 0.562 |
| | zlib | 0.538 [0.503, 0.571] | 0.6% (0.6%) | 0.0% (0.0%) | – |
| | blind | 0.503 [0.456, 0.543] | 1.2% (1.2%) | 0.0% (0.0%) | – |
| 100 tok ×1000 | Min-K% | **0.613** [0.574, 0.648] | 1.0% (0.8%) | 0.0% (0.0%) | 0.599 |
| | loss | 0.597 [0.561, 0.631] | 0.6% (0.4%) | 0.0% (0.0%) | 0.611 |
| | zlib | 0.567 [0.530, 0.599] | 1.0% (0.6%) | 0.2% (0.0%) | – |
| | blind | 0.487 [0.439, 0.529] | 1.6% (2.4%) | 1.0% (1.2%) | – |

**Replication check.** Our loss and Min-K% AUCs are within 0.03 of the paper's Table 2 in 17 of 18 cells (L50 ×1000 Min-K%: 0.579 vs 0.610). So the pipeline reproduces the published numbers, and Dotlet's scores behave as the literature says.

**Does Dotlet beat the blind baseline?** One trap at a time, Dotlet's Min-K% clearly beats the blind baseline only for 100-token traps seen 1,000 times, where their AUC intervals don't overlap. Even there it catches about 1% of traps at a 1% false-alarm rate, no better than chance. In the other settings neither is clearly distinguishable from chance. The baseline's intervals all include 0.5, so the dataset itself gives nothing away.

**Unusual wording helps.** For 100-token traps seen 1,000 times, Min-K% AUC is 0.48 in the most predictable tenth of traps (bucket 0) and 0.68–0.76 in each tenth of the least predictable half (buckets 5–9). This matches the paper's finding that high-perplexity traps are easier to detect.

## 2. Collections: one decision and one p-value each

A "publisher" collection is n planted traps tested against n never-planted traps from the separate set, using Dotlet's full `mia` verdict. A never-planted collection uses n never-planted test traps instead, so any flag is a false alarm. There are 100 collections per cell, flagged on STRONG for Min-K%. The 95% Wilson interval for 40/100 is 31–50%; for 0/100 it is 0–4%.

**Planted traps: share of collections flagged STRONG**

| Setting | n = 10 | n = 50 | n = 100 |
|---|---|---|---|
| 25 tok ×10 | 1% | 0% | 4% |
| 25 tok ×100 | 0% | 3% | 4% |
| 25 tok ×1000 | 0% | 4% | 7% |
| 50 tok ×10 | 1% | 1% | 1% |
| 50 tok ×100 | 1% | 2% | 2% |
| 50 tok ×1000 | 1% | 12% | 16% |
| 100 tok ×10 | 0% | 1% | 3% |
| 100 tok ×100 | 2% | 0% | 4% |
| 100 tok ×1000 | 4% | 22% | **40%** |

**False alarms.** Never-planted collections flagged STRONG:

| Length | n = 10 | n = 50 | n = 100 |
|---|---|---|---|
| 25 tok | 0/100 | 1/100 | 1/100 |
| 50 tok | 0/100 | 0/100 | 0/100 |
| 100 tok | 1/100 | 0/100 | 0/100 |

That is 3 of 900 in total. Counting SOME or STRONG, it is 26 of 900 (2.9%, against a 5% design).

On loss and zlib, STRONG flags on planted collections were rarer: for 100 tok ×1000 with n = 100, 16% and 7%. Min-K%, Dotlet's primary score, is the best of the three.

## How this differs from the brief, and why

- **Collection sizes are 10, 50 and 100, not 100 and 1,000.** Each setting has only 500 planted traps, so 1,000-trap collections are impossible. A 1,000-trap test would need a model with more planted text, or a new planting experiment.
- **Collections overlap.** They are drawn from pools of 500 (planted) and about 2,000 (controls), so the 100 collections per cell share traps and are not independent. The intervals above are therefore somewhat optimistic.
- **There is no "seen once" setting.** The released data has none.
- **No Ratio attack.** The paper's strongest method divides by a reference model's loss (LLaMA-2 7B). That model is 13 GB and needs a GPU, so it was not run. It is not part of Dotlet. For comparison, the paper reports AUC 0.748 for 100 tok ×1000 with Ratio, vs 0.599 for Min-K%.
- **Dotlet's chunking was bypassed.** Dotlet cuts text into 200-word chunks and drops pieces under 100 words, which would drop every trap. Its scores and verdict were applied to whole traps instead.
- **The Pythia/MIMIR run from the original brief has not been done.** The MIMIR dataset is gated on Hugging Face and access was not granted. This trap experiment replaces it as the ground-truth test.

## Limits for commercial models

- **No token probabilities.** Commercial chat models (Claude, GPT, Gemini) don't return the per-token probabilities this test needs, so none of these numbers apply to them directly. They can only be tested with Dotlet's completion probe, which this report did not measure.
- **They resist reciting.** Many are trained not to reproduce copyrighted text, which makes a "no evidence" result even weaker.
- **Bigger models may differ.** They memorise more per repetition, so detection could be better than on a 1.3B model. Their training data is also far larger and is deduplicated, which removes repeated passages, so it could be worse. These results don't tell us which.
- **Nothing here says how often a real publisher's text appears in a commercial model's training data.** Detection depends mostly on that number.

## What this means for publishers

- **Dotlet's verdict is safe from false alarms here.** STRONG fired on 0.3% of never-planted collections.
- **But it is weak at catching training on this kind of text.** Even favourable conditions (100-token passages, seen 1,000 times, 100 of them) give a 40% catch rate on a 1.3B model. For a publisher's archive, where a typical article may appear only a handful of times in training data, expect "no significant evidence" even if the model trained on it.
- **For watermarking, design traps around these numbers:** about 100 tokens or longer, unusual wording, at least 100 distinct published traps, and on the order of 1,000 appearances each. Dotlet's new `watermark` feature is set up this way; see below.

## Watermark false-alarm check

`watermark_null.py` runs `dotlet watermark verify` (Dotlet branch `claude/watermark`) on CroissantLLM with 10 freshly made keys. Each key has 200 traps of 60 words: 100 published and 100 secret. The model was trained long before these keys existed, so any flag is a false alarm.

- **Min-K% (primary):** 0 of 10 keys flagged STRONG, and none flagged SOME. Median AUC was 0.48 and p-values ranged from 0.37 to 0.95.
- **Other scores:** one key got SOME on zlib (p = 0.011), which is within what chance gives across 30 secondary tests.

This shows the published-vs-secret design does not raise false alarms on a real model. It cannot show how well the watermark *detects* training, because no available model was trained on these traps. Section 2 is the best available guide: 100-token traps seen 1,000 times, 100 of them, were flagged in 40% of collections. Dotlet's traps use random wording, which should help (see the perplexity finding above), but that is not yet measured. Results are in `watermark_null_summary.json`.

## Rerun

From `validation/`, with Dotlet commit `7dff85b` on `PYTHONPATH`:

```bash
bash traps/run.sh
```

Scoring about 12,000 traps takes about 2 hours on 4 CPU cores. It caches to `traps/results/trap_logprobs.json` and resumes if stopped. The analysis takes about 15 minutes.
