# Adversarial review of Addenda I–M (Pythia phases 4–6)

> Paths: this review was written on the machine where the study ran. Its scripts, referenced below under
> `/home/claude/review_scratch/`, are in [`scripts/i_to_o/`](scripts/i_to_o/), unchanged; `/home/claude/scratch/` is
> [`exploratory/`](../exploratory/) and `/home/claude/belief-budget/` is the root of this repository.

Reviewer: separate agent, working from the saved per-token losses only. Every number below was recomputed with
my own loader (`/home/claude/review_scratch/rl.py`), which rebuilds the token mask (gains > 1 nat in both 410m
runs: 91,809 tokens, as frozen), the 76 documents and the kinds from `results/pythia/` without importing the
project's analysis code. Scripts: `/home/claude/review_scratch/c*.py`. Nothing in the repository was changed.

Things I did besides arithmetic on the `.npy` files: read the Pythia README and the 160m config on GitHub, the
PolyPythias paper (arXiv 2503.09543) and the paper cited in Addendum K (arXiv 2610.30884, appendix A.4.1); read
the storage order of a Pythia checkpoint already on disk (`hf_cache/ckpt/pythia-14m_step64000`); and ran that local
14m checkpoint offline (HF_HUB_OFFLINE=1) to measure fp16 rounding noise. No model was downloaded. One web fetch of
the Hugging Face model-card page for pythia-14m was blocked by the permission system before it ran; nothing was sent.

## Verdicts at a glance

| # | Claim | Verdict |
|---|---|---|
| 1 | Persistence 0.04–0.06 at 4k for every size; size of disagreement constant | Persistence numbers reproduce and are robust, but **410m is 0.020, not 0.04–0.06**; disagreement **halves for 410m** and falls ~20% for 160m. A side claim in OUTCOMES (path correction changes ≤ 0.02) is **false for 160m** |
| 2 | One curve in learning-rate-weighted steps despite 3.3× peak LRs; beats plain steps | Schedule assumption checks out, but the clock is **normalised per model, so it is the same function of step for every size**: the collapse says nothing about learning rate. A clock in actual learning rate fits **2.5–3× worse**. A **plain-step power law fits better** than the LR curve. A **clock-free null predicts the new values as well** (6 of 7) |
| 3 | 14%/19% renewed per 1,000 steps; averaging lowers disagreement 11–13% | Numbers reproduce, but correlations **do not depend on the gap** (1k or 22k steps: same), so "per 1,000 steps" is wrong; **~70–75% of the fast part is the seed-1 runs' checkpoint noise** (2–3× the originals') |
| 4 | Shared start forgotten; 0.014 without ws1, −0.142 frozen; course 0.11…0.93 | **Both lasting-share numbers and the "outlier run" story come from one token** (a UTF-8 byte fragment where weight-seed 1 has a loss of 308 nats). Corrected: +0.03 to +0.10, not 0. Course is one pair and **sits at 0.92–0.94 from 8k to the end**. **Weight-seed 1 shares the original's data order** per the paper the addendum cites |
| 5 | Systematic departure grows late for 70m and 160m | **False for 70m** (no growth after 64k; none at all without document 37, which carries 56% of it). 160m: true, but about **half the frozen late growth is 28 byte-fragment tokens plus doc 37** |
| 6 | Disagreement 3–4× larger on content tokens than on function words and copies; all kinds same pace | Function-word contrast survives difficulty matching (reduced); **the copy contrast is mostly a difficulty effect**; kinds' turnover differs by up to 0.17 with non-overlapping intervals |
| 7 | Slump ≈ ⅔ local, ⅓ lost distant text | 160m 0.34 [0.14, 0.54]; **70m 0.26 [0.10, 0.39]**; with doc 37 included both intervals include 0; one run, two checkpoints |

---

## Claim 1 — persistence of the run-to-run difference

**Recomputed (mask as frozen):** persistence at 4k / 16k / 32k / 64k:
14m 0.050 / 0.173 / 0.268 / 0.441; 31m 0.060 / 0.135 / 0.225 / 0.349; 70m 0.064 / 0.118 / 0.193 / 0.355;
160m 0.039 / 0.111 / 0.185 / 0.327; **410m 0.020 [0.010, 0.032]** / 0.116 / 0.225 / 0.453. Identical to `outcomes_j.json`.

**What is wrong**
- "0.04–0.06 for every size (14m–410m)" is false for 410m (0.020). The frozen J2 itself found 14m − 410m =
  +0.029 [+0.005, +0.046]. Correct range: 0.02–0.06 (0.04–0.06 for 14m–160m).
- "The size of the disagreement stays roughly constant" (half-variance of the difference, frozen mask):

  | | 2k | 4k | 8k | 16k | 32k | 64k | 100k | 143k |
  |---|---|---|---|---|---|---|---|---|
  | 14m | 0.704 | 0.605 | 0.571 | 0.560 | 0.561 | 0.550 | 0.647 | 0.566 |
  | 31m | 0.541 | 0.492 | 0.489 | 0.472 | 0.468 | 0.503 | 0.508 | 0.464 |
  | 70m | 0.470 | 0.433 | 0.407 | 0.409 | 0.401 | 0.399 | 0.422 | 0.401 |
  | 160m | 0.415 | 0.372 | 0.365 | 0.329 | 0.332 | 0.321 | 0.312 | 0.336 (0.309 capped) |
  | 410m | 0.368 | 0.336 | 0.305 | 0.279 | 0.266 | 0.248 | – | **0.195** |

  Roughly constant from ~8k for 14m–70m; 160m falls ~20%; 410m falls 47% from 2k and 36% from 8k. OUTCOMES says
  "0.38 falling to 0.25 for 410m": 0.25 is the 64k value, the end value is 0.195. The 14m bump at 100k is the
  seed-1 run's loss spike (mean 3.755 at 100k against 3.616 at 32k).
- OUTCOMES (J, "Also reported"): "Removing each run's position on the path … changes these by at most 0.02." False
  for 160m: 0.518 → 0.372 at 100k, 0.327 → 0.288 at 64k, 0.060 → 0.086 at 8k (`outcomes_j.json`, confirmed in
  `c1_pathcorr.py`). For the 160m, the path-corrected end-of-training difference has 26% more variance than the plain
  one: the original's slump moves it back along the 410m path, and that move becomes part of the "difference".

**Alternatives tested (the main finding holds against all of them)**
- *Token mask tied to the 410m* (for the 410m pair the mask is chosen on both runs' own final losses). Mask built
  instead from two unrelated 160m runs: 410m persistence at 4k 0.018 (vs 0.020), end disagreement 0.198 (vs 0.195).
  No selection artefact.
- *Document 37 / a few documents.* Without doc 37: 4k values 0.041, 0.054, 0.061, 0.042, 0.019. Leave-one-document-out
  ranges are within ±0.02 everywhere (although the top three documents carry 36–59% of the covariance).
- *Heavy tails.* Capping losses at 20 nats changes persistence by ≤ 0.002, except 160m (+0.015 at 64k, +0.018 at 100k).
- *Is persistence low only because the end-of-training difference sits on tokens not yet learned at 4k?* No. Tokens
  both runs already predict with loss < 1 at 4k (22–36k tokens; selected on step-4k values only): persistence 0.006–0.033.
  Tokens the 410m half-learned by step 1,000: 0.029–0.060. **Trap to avoid:** selecting "learned by 4k" with the
  runs' own *final* losses (loss at 4k within 0.25 of the final, in both runs) gives 0.33–0.46, but that selection
  bounds the change and builds the correlation in (`c1_early.py`, annotated).
- *Checkpoint noise in the end point.* Against the average of the last four checkpoints instead of step 143k,
  persistence at 4k is 0.053 (14m) and 0.065 (31m). Unchanged conclusion.
- *A mechanism the text does not mention: the data stream.* The original-minus-seed-1 difference of one size
  correlates with another size's at the **same step** (160m × 410m 0.12–0.13 at 8k–32k; 70m × 160m ~0.09; 14m × 31m
  0.06–0.08) and ≈ 0 at mismatched steps (`c2_dataorder.py`). The original runs of all sizes share a data order
  (and presumably so do the seed-1 runs), so part of each step's difference is time-locked to the recent data and
  must turn over. This also gives a reason, other than a common clock, for the sizes to look alike in claim 2.

**One check that settles the wording:** print the disagreement series above per size, and state 410m separately.

---

## Claim 2 — one clock in learning-rate-weighted steps

**Schedule assumption: consistent with what is published.** Pythia README table: LR 1.0e-3 for 14M, 31M and 70M,
6.0e-4 for 160M, 3.0e-4 for 410M ([README](https://raw.githubusercontent.com/EleutherAI/pythia/main/README.md)).
The 160m config in the repository ([pythia-160m-deduped.yml](https://github.com/EleutherAI/pythia/blob/main/models/160M/pythia-160m-deduped.yml)):
lr 0.0006, min_lr 0.00006, cosine, lr-decay-iters 143000 = train-iters, warmup 0.01, fp16. I could not open the
`models/` directory listing (blocked by robots), so the 14m/31m and non-deduped 160m `.yml` files themselves are
unchecked. PolyPythias ([arXiv 2503.09543](https://arxiv.org/html/2503.09543v2)) says the new runs keep Pythia's
hyperparameters, data and codebase and change only the seeds (GPT-NeoX v1.0; documents shuffled before packing).
`turnover.py` implements exactly this schedule.

**Recomputed:** the frozen fit on the 29 values seen at the time: A = 0.873, k = 3.3e-5, rms 0.041; plain-step
exponential rms 0.058. Refit on all 47: 0.045 vs 0.085. All as reported.

**What is wrong**
1. **The clock contains no learning rate that differs between sizes.** `turnover.py` counts each step's learning
   rate *as a fraction of that model's peak*, so x(step) is the same function for 14m and 410m. "All sizes fall on
   one curve in learning-rate-weighted steps, although peak learning rates differ 3.3×" is therefore the same
   statement as "all sizes have similar persistence at the same step". The collapse across sizes is not evidence
   for a learning-rate clock. A clock in the learning rate actually applied (peak × schedule) fits much worse:
   rms 0.132 vs 0.041 (29 values), 0.114 vs 0.045 (47). If anything, the turnover does **not** scale with the
   learning rate. The phrase "although peak learning rates differ 3.3×" should go or be reversed.
2. **"Beats plain steps (rms 0.045 vs 0.085)" compares two exponentials.** A two-parameter power law in plain
   steps, p = A·(t/143k)^b, fits better in sample: rms 0.026 on the 29 freeze-time values, 0.0375 on all 47.
   Out of sample (both fitted at freeze time): on the 7 L1 values the LR curve has rms 0.079 (6/7 within 0.10), the
   power law 0.077 (5/7); on the ten late 14m/31m values (120k–142k) the LR curve wins, 0.049 vs 0.061. The only
   evidence for the LR clock is that late plateau, which is mostly the seed-1 runs' checkpoint noise (claim 3).
3. **"Predicted 6 of 7 new values within 0.10" is no better than a clock-free null.** Predicting each new value by
   the mean of the sizes already seen at the same step also gets 6/7 within 0.10, rms 0.077 (curve: 0.079). The
   ±0.10 band is wider than the predicted values at 8k–32k (0.08–0.18). Every informative new value (64k, 100k) lies
   **below** the curve: −0.047, −0.074, −0.081, −0.171, and L2 at 64k −0.073.
4. **"All sizes fall on one curve" holds early, not late.** Spread across sizes at the same step: 0.04 (4k, 8k),
   0.06 (16k), 0.08 (32k), 0.13 (64k), 0.18 (100k: 0.52–0.70). Fitting one curve per size: A runs from 0.65 (160m)
   to 0.87 (14m); rms 0.028 against 0.045 for one curve. On the 47-value refit every late 14m residual is positive
   (+0.03 to +0.07) and every late 31m/70m/160m residual negative.
5. Reproducibility: `pythia/clock_fit.py` now reads the full `outcomes_j.json` and fits every value ≥ 2,000, so
   re-running it gives A ≈ 0.83, not the frozen 0.870. Freeze the 29-value subset in the script.

**Suggested wording:** "Persistence rises with training at a similar pace in all sizes when time is counted in
steps (the sizes spread apart after 32k). The sizes' peak learning rates differ 3.3×, yet a clock in actual
learning rate fits 2.5–3 times worse, so the pace is not set by the learning rate. Within the common schedule, an
exponential in learning-rate-weighted steps and a power law in steps fit about equally well."
**One check:** add the absolute-LR and plain-step power-law fits to `turnover.py` and report all three. A real
test of a learning-rate clock needs runs with different schedule shapes, which Pythia does not have.

---

## Claim 3 — a fast part renewed every 1,000 steps

**Recomputed:** adjacent late checkpoints correlate 0.837–0.861 (14m) and 0.761–0.808 (31m). Averaging the last four
checkpoints lowers the disagreement by 11.3% and 13.2%. As reported.

**What is wrong**
1. **The correlation does not depend on the gap.** Correlation between the run difference at two late checkpoints, 14m:
   142k–143k (1k apart) 0.861, 141k–142k 0.851, 120k–133k (13k) 0.837, **120k–142k (22k) 0.826, 120k–143k (23k)
   0.822**. 31m: 0.808 at 1k, 0.740 at 23k. If 14% were renewed every 1,000 steps, checkpoints 22k apart would
   correlate about 0.86^22 ≈ 0.04. The data show a **checkpoint-specific component** (~14% / ~19% of the variance)
   that does not accumulate and lives on a timescale shorter than the 1,000-step spacing, plus a slow part that barely
   moves after 120k. "Renewed within each 1,000 steps" and OUTCOMES' "made in the last 1,000 steps" are wrong.
2. **Most of it belongs to the seed-1 runs.** Variance of each run's own per-token change between adjacent
   checkpoints (means removed): 14m original 0.079–0.089, 14m-seed1 0.24–0.27 (3×); 31m original 0.12–0.16, seed1
   0.23–0.29 (2×). As shares of the variance of the difference: 14m 0.037 (original) + 0.112 (seed 1); 31m
   0.069 + 0.141. Averaging only the original's last four checkpoints lowers the disagreement 2.4% (14m) / 4.7% (31m);
   averaging only seed-1's 8.9% / 8.5%. **Two runs like the originals would show a fast part of ~7% (14m) and ~14%
   (31m), not 14% and 19%.** The level-off at A = 0.87 in claim 2 is set by this.
3. **The seed-1 runs are not exchangeable with the originals late in training.** All-token mean loss, original vs
   seed 1: 14m 3.637 / 3.616 at 32k, 3.547 / **3.755** at 100k, 3.525 / 3.657 at the end; 31m 3.232 / 3.208 at 32k,
   3.141 / 3.215 at the end. The seed-1 runs get worse after 32k while the originals improve. The 14m seed-1 run's
   mean also moves by up to 0.023 nats between adjacent late checkpoints (original 14m ≤ 0.006; for 31m both runs
   move ≤ 0.011, so there the difference is only in the per-token changes). PolyPythias reports a mid-training performance
   drop for its small models; the original 14m and 31m (trained separately, Nov 2023) do not show one here. Whatever
   the cause (code version, hardware, a configuration difference), claims 1–3 compare one original run with one
   run from a different-behaving family.
4. Checkpoint precision is ruled out: both families store fp16 (`torch_dtype: float16` in all cached configs).
   Re-rounding every weight of the local 14m@64k checkpoint by one fp16 step changes per-token losses with variance
   5e-6 (mean |Δ| 0.0016 nats), against 0.04–0.13 for the per-checkpoint component. My forward pass matched the
   stored losses to 2e-5.

**Suggested wording:** "Each late checkpoint carries a component of the difference (~14% for 14m, ~19% for 31m) that
no other checkpoint shares, whether 1,000 or 22,000 steps away; about three quarters of it comes from the
PolyPythias seed-1 runs, whose checkpoints fluctuate 2–3× more than the originals'."
**One check:** score seed 2 of the 14m at 141k–143k (3 × 28 MB, when downloads allow). A seed-1-vs-seed-2 fast
part of ~22% against ~14% for original-vs-seed-1 would confirm that it is a property of the PolyPythias runs.

---

## Claim 4 — a shared start is forgotten

### 4a. One token makes the frozen number and the "outlier run"
Token 97495 (document 75, a GitHub userscript, position 310; the target is a UTF-8 byte fragment right after `//`,
the start of a non-ASCII comment) is **inside the token mask**. Losses at step 143k: **weight-seed 1 308.0 nats**,
original 105.5, data-seed 1 42.9, seed 1 36.0, data-seed 2 26.9, seed 2 8.5 (410m 7.7; original 12.7 at 100k).
With that one token removed, or with losses capped at 20 or 30 nats:

| | frozen | token removed | capped at 20 |
|---|---|---|---|
| lasting share, all six runs (frozen design) | −0.142 | +0.041 | +0.045 |
| lasting share, weight-seed 1 left out | +0.014 | +0.034 | +0.036 [0.024, 0.052] |
| over all tokens (frozen robustness) | −0.009 | – | +0.056 |
| weight-seed 1's pairs | 0.52–0.84 | 0.30–0.35 | 0.29–0.35 |
| other pairs | 0.30–0.37 | 0.29–0.31 | 0.29–0.32 |

- "Weight-seed 1 … disagrees with each of them about twice as much (0.52–0.84 against 0.30–0.37)" (OUTCOMES, D54)
  is one token. Its 0.07-nat worse mean is real but irrelevant here, because means are removed.
- The same token inflates the original's pairs (original vs seed 2 0.365 → 0.314). The original sits in 2 of 3
  same-start pairs but only 2 of 7 other-start pairs, which biased the headline 0.014 down.
- The all-token figures are dominated by unmasked tokens with losses of 170–344 nats (maxima: original 250,
  data-seed 2 170, weight-seed 1 344).

### 4b. The real uncertainty is runs, not documents
Document-bootstrap intervals hold the six runs fixed. With losses capped at 20:
- Simple means, weight-seed 1 out: **0.036 [0.024, 0.052]**. Weight-seed 1 in, with original–weight-seed 1 dropped
  (see 4d): 0.041 [0.034, 0.049].
- Pair model with one effect per run (the original and data-seed 2 are "high-disagreement" runs): same-start pairs
  disagree **8.1% less** (SE 1.8%, 4 degrees of freedom); with weight-seed 1 included, 10% [doc bootstrap 6%, 15%].
- But leaving out either other-start run turns that estimate to −0.23 (1 degree of freedom). With three or four
  same-start runs the start effect cannot be pinned down to better than roughly ±0.1.

So K1 passes, and the point estimates are small (0.03–0.10), but "runs that share a start end up disagreeing as much
as runs that do not" is not supported as a zero. Say "at most about 10% less, possibly a few per cent less."

### 4c. One course pair cannot carry the time course
Ratio (original − data-seed 1) / (original − seed 1): 0.111, 0.540, 0.758, 0.892, 0.942, 0.927 at steps 128, 512,
2k, 8k, 32k, 64k, and **0.923 (0.933 capped) at 143k**. From 8k to the end the same pair never gets closer to 1.
At the end, the 21 possible single-pair ratios among the five non-weight-seed runs range **0.917–1.019** (median 0.963).
So 0.89–0.94 fits "fully forgotten" and "a lasting ~5–8% mark" equally well. The early points (0.11, 0.54, 0.76) lie
far outside that spread, so "the shared start is visible for the first few thousand steps" is supported.
"Forgotten by about step 8,000" is not. K2's interval [0.743, 0.773] ignores which pair was chosen (about ±0.05 at the
end), so "failed narrowly" reads more into 0.758 than the design allows.

**The figure** (`figures/pythia_turnover.png`, right panel) leaves out the course pair's own end value (0.92). At
143k it plots a different statistic instead (all pairs, weight-seed 1 out: 0.986, inflated by the token), so the
line appears to reach 1. The band is document-bootstrap only.

### 4d. Is "same start" justified?
- `startcheck.py` hashes the first 4 KB of storages `data/0`–`data/5`. In a Pythia checkpoint on disk (same GPT-NeoX
  layout) these are: embed_in.weight, layer-0 input_layernorm.weight and .bias, post_attention_layernorm.weight and
  .bias, layer-0 query_key_value.weight (`storage_order.py`). At steps 0 and 1 the four LayerNorm tensors are
  ones and zeros in every run whatever the seed. The check therefore rests on **2 × 2,048 random values** (first rows
  of the embedding and of one QKV matrix). That is enough to show the initialisation random numbers matched, and the
  cited paper ([arXiv 2610.30884](https://arxiv.org/pdf/2610.30884), A.4.1) compared all 50 randomly initialised
  tensors. Same start is justified for data-seed 1 and 2, and for weight-seed 1 from step 1.
- **Wrong: "So weight-seed 1 is used as a same-start run with its own data order."** The same paper concludes that
  the weight-seed models share the original's initialisation **and data order**. They differ in optimiser history
  (Adam moments from a first gradient taken at their own initial weights, kept after the reset) and in numerics,
  making them "a perturbed reproduction of Pythia-160M". A hash mismatch at step 2 cannot tell a different first
  batch from a different optimiser state. So the original–weight-seed 1 pair is same start **and** same data, and
  the frozen K design misclassifies it. (The new Addendum N now assumes the same data order.) Our losses agree:
  original–weight-seed 1 is the closest pair at 64k (0.263 against 0.29–0.32 for every other pair; 0.82 of original
  vs seed 1), then 0.89 at 100k and 0.95 at the end.

**One check:** fit the run-effects pair model on capped losses (`c4_dyadic.py`) and report it beside the simple
means; add the course pair's 143k value to the figure. Settling the time course needs a second course pair
(data-seed 2 and seed 2 at 2k/8k/32k), i.e. downloads.

---

## Claim 5 — the systematic departure grows late for 70m and 160m

Systematic variance (covariance of the two runs' residuals from their own 410m paths), recomputed:

| | 4k | 16k | 32k | 64k | 100k | 143k |
|---|---|---|---|---|---|---|
| 70m, frozen | 0.138 | 0.219 | 0.220 | 0.268 | 0.295 | 0.292 |
| 70m, doc 37 out, losses capped at 20 | 0.131 | 0.125 | 0.138 | 0.141 | 0.152 | 0.144 |
| 160m, frozen | 0.024 | 0.042 | 0.048 | 0.043 | 0.060 | 0.112 |
| 160m, doc 37 out, capped | 0.023 | 0.033 | 0.040 | 0.041 | 0.049 | 0.071 |

- **70m: no late growth.** Frozen end − 64k +0.024 [−0.003, +0.059]; end − 100k −0.003 [−0.015, +0.007]. The rise is
  between 4k and 64k, and even end − 4k is +0.154 [−0.001, +0.382]. **Document 37 carries 56% of the 70m's
  end-of-training systematic covariance** (16% at 4k). Without it the 70m does not grow at all: +0.013
  [−0.006, +0.037]. The frozen I3 "pass" for 70m is the JSON page.
- **160m: grows late, but by less.** The single byte-fragment token above contributes 0.028 of the 0.112 at the end.
  Across 28 byte-fragment tokens in the mask (docs 41, 63, 69, 75), the original's mean loss jumps from 3.0 at 100k
  to 6.75 at 143k (weight-seed 1: 2.9 → 13.8). Without them and doc 37: end − 100k **+0.022 [+0.013, +0.034]**
  (frozen +0.052). "Half of it after step 100,000" becomes about 30%.
- The same caveat applies to I1. Without doc 37 the systematic share is 0.065 (31m, frozen 0.098) and 0.072 (70m,
  frozen 0.134): still inside 5–30%, but halved.
- Minor: 410m-seed1 has no checkpoint between 8k and 16k, which is exactly where the 160m matches it at 100k and
  at the end (λ 0.35, 0.09). Run 1's learned-first prediction is a blend across an 8,000-step gap.

**Suggested wording:** "For the 160m the systematic departure keeps growing to the end (about +0.02 after step
100,000, a third of its final size, excluding the JSON page and 28 byte-fragment tokens whose losses blow up at the
last checkpoint). For the 70m it does not grow after step 64,000, and without the JSON page it does not grow at all."
**One check:** rerun `phase4.py`'s trajectory with doc 37 left out and losses capped, and print both.

---

## Claim 6 — disagreement sits on content tokens

**Recomputed** (doc 37 out, as in `explore_kind_turnover.py`): 14m names 0.94, pieces 1.19, words 0.73, function
words 0.28, copies 0.33; 410m 0.48, 0.33, 0.38, 0.12, 0.08. As reported. Raw ratios across kinds and sizes span
2.2–6.2, not "3–4".

**Alternative: difficulty.** Disagreement climbs steeply with how hard a token is. By decile of the 410m's loss,
14m's per-token disagreement goes 0.16 → 0.81, and 160m's 0.01 → 0.96. Copies (mean 410m loss 0.61) and function
words (1.89) are easy; names (3.32) and other words (3.66) are hard.
- Matched on small-model difficulty (deciles of another size's mean loss), **copies are not low**. Names are
  0.8–1.5×, pieces 1.1–2.1× and other words 0.6–1.2× the disagreement of copies at the same difficulty.
- Function words stay lowest, at about 0.4–0.5× copies. Relative to function words: names 2.0–3.0×, pieces
  2.7–4.4×, other words 1.5–2.2×. Matched on 410m-loss deciles instead: names 2.6–4.1×, pieces 3.4–4.7×, words
  1.9–2.6×, copies 1.9–2.1× function words.

So the "copies" half of the claim is mostly a difficulty effect. The function-word contrast survives, smaller.

**"All kinds turn over at about the same pace":** persistence at 64k by kind spans 0.37–0.48 (14m), 0.31–0.40 (31m),
0.30–0.40 (70m), 0.21–0.38 (160m) and 0.36–0.51 (410m). Several document-bootstrap intervals do not overlap: 14m
names 0.37 [0.34, 0.40] vs pieces 0.48 [0.45, 0.52]; 31m copies 0.32 [0.28, 0.36] vs words 0.40 [0.38, 0.41]; 160m
copies 0.29 [0.26, 0.33] vs words 0.38 [0.36, 0.39]. Copies and symbols turn over faster. The spread across kinds
within one size is as large as the spread across sizes at 64k that claim 2 calls one curve.

**Suggested wording:** "Disagreement grows with how uncertain the models are about a token. At equal uncertainty,
function words are disagreed on about half as much as other tokens; the low disagreement on copies comes from their
being easy." **One check:** a regression of the per-token squared difference on kind, with difficulty-decile fixed
effects from a third model and document-bootstrap intervals (`c6_kinds2.py` does the matching version).

---

## Claim 7 — the late slump: two thirds local, one third distant text

**Recomputed** (original runs, steps 64k → 143k, positions ≥ 128, doc 37 out; 300 document-bootstrap draws). Share
of the rise in full-context loss that is lost benefit from text beyond 64–127 tokens:
- 70m: full +0.032, short-context +0.024, benefit −0.008: **0.26 [0.10, 0.39]**
- 160m: full +0.035, short-context +0.023, benefit −0.012: **0.34 [0.14, 0.54]**; capped at 20: 0.38 [0.17, 0.59]
- with doc 37 included: 70m **0.17 [−0.07, 0.37]**, 160m **0.26 [−0.03, 0.52]**
- control 31m (no slump): the benefit rises by +0.004 [−0.001, +0.010].

**Problems**
- The 70m figure is a quarter, not a third. The intervals span a factor of 2–4.
- Whether the distant part differs from 0 depends on leaving out doc 37.
- The evidence is one run per size and one pair of checkpoints. For the 160m the full loss is flat from 64k to 100k
  (2.5026 → 2.5020), and the benefit may already have moved then: there is no 100k short-context score.
- In the 70m, the lost benefit is entirely on non-copy tokens (122% of the total), while far copies (source ≥ 128
  tokens back) *gain* benefit (+0.011 per token). So for 70m it is not lost long-range copying. In the 160m, far
  copies lose 0.021 per token but carry only 16% of the total.
- The benefit is a difference of log losses and can move with a global change in confidence alone. No logits were
  saved, so this cannot be checked by re-calibrating.

**Suggested wording:** "In the original runs, roughly a quarter (70m) to a third (160m) of the late rise is lost use
of text beyond 64–127 tokens (intervals 0.10–0.39 and 0.14–0.54, JSON page excluded). The rest appears with short
context too." **One check:** score 160m-seed1, which also slumps (2.4735 → 2.5023), with short context at 100k and
143k.

---

## Cross-cutting problems

1. **Heavy-tailed per-token losses.** Losses reach 105–344 nats on a handful of tokens (mostly UTF-8 byte fragments)
   at the final checkpoints of the 160m runs. Every variance-type statistic (disagreement, systematic variance,
   lasting share, correlation of changes) should be shown with losses capped (e.g. at 20 nats) or with a trimmed
   estimator. Correlation-type statistics (persistence) are robust, except for 160m (+0.015).
2. **Document 37 again.** It carries half of the 31m and 70m systematic departure (I1), all of the 70m growth (claim 5),
   and decides whether claim 7's distant part differs from 0.
3. **The two runs per size are not exchangeable** (claim 3, point 3). This affects claims 1–3 and the noise share in I.
4. **Intervals ignore run-to-run variation.** For K, and for every one-pair-per-size statement in J/L/M, the
   variation between runs (which runs, which pair) is the main uncertainty, and no interval includes it.
5. **Addendum N (committed 21:17) rests on the outlier token.** Its premise ("original vs weight-seed 1 0.51,
   against 0.12 … and 0.19" for the 100k → 143k change) is that token. Without it, or with losses capped at 20, the
   values are **0.157, 0.033 and 0.075** (`cN_change.py`). The 64k → 100k values (0.16 vs 0.01–0.03) are robust.
   N1's and N2's thresholds of 0.3 for 100k → 143k were set on the inflated value and will probably fail for that
   reason, not because of data order. `phase7.py` should cap losses before scoring weight-seed 2.

## Do not put in the report as written

- "0.04–0.06 for every size (14m–410m)" (410m is 0.020) and "size stays roughly constant" for all sizes (410m halves).
- "Removing each run's position on the path … changes these by at most 0.02" (160m: −0.146 at 100k).
- "…fall on one curve when time is counted in learning-rate-weighted steps, although peak learning rates differ
  3.3×", "beats plain steps (0.045 vs 0.085)", and the panel title "turn over on one clock".
- "Renewed within each 1,000 steps" / "made in the last 1,000 steps", and the 14%/19% as a general property of
  training.
- K1's −0.142, the "over all tokens −0.009", the "outlier weight-seed-1 run … twice as much", the 0.014 [−0.025, 0.046],
  "runs that share a start end up disagreeing as much as runs that do not", "forgotten by about step 8,000", and the
  right panel of `pythia_turnover.png` as drawn.
- "Weight-seed 1 … a same-start run with its own data order" (contradicted by the paper the addendum cites).
- "Grows late for 70m" and "half of it after step 100,000" for the 160m.
- "3–4 times larger … than on function words and copies" and "all kinds turn over at about the same pace".
- "About one third lost use of distant text" for the 70m.

## Summary of the most serious problems

1. **One token decides claim 4.** A UTF-8 byte fragment where weight-seed 1 scores 308 nats (the original 105) makes
   the frozen lasting share −0.142, makes weight-seed 1 look "twice as different", and biases the headline 0.014.
   Handled properly, the lasting share is +0.03 to +0.10: small, not zero. The same token inflates Addendum N's
   premise (0.51 → 0.16) and a quarter of the 160m's end-of-training systematic departure.
2. **The learning-rate clock is not tested by these data.** It is normalised per model, so it is identical across
   sizes. A clock in actual learning rate fits 2.5–3× worse, a plain-step power law fits better, and a clock-free null
   predicts the new values as well.
3. **The "fast part" is mostly the PolyPythias seed-1 runs' checkpoint noise** (2–3× the originals', ~70–75% of it)
   and does not grow with the gap between checkpoints. The 14m/31m seed-1 runs also degrade late while the originals
   improve, so the pairs are not exchangeable.
4. **Weight-seed 1 shares the original's data order** according to the paper Addendum K cites. The frozen K design
   misclassifies one pair, and the "same start, own data order" sentence is wrong.
5. **The 70m "late growth" of the systematic departure does not exist**: none after 64k, and none at all without
   document 37, which carries 56% of it.
6. **Smaller wording errors that are easy to fix**: 410m persistence 0.020; 410m disagreement halves; path
   correction changes 160m by 0.15; copies' low disagreement is difficulty; the 70m slump split is a quarter, not a
   third, with intervals that include 0 when doc 37 is kept.
