# Adversarial review of Addenda P, Q, R and the bottom-line split (29 Dec)

> Paths: this review was written on the machine where the study ran. Its scripts, referenced below under
> `/home/claude/review2_scratch/`, are in [`scripts/p_to_r/`](scripts/p_to_r/), unchanged; `/home/claude/scratch/` is
> [`exploratory/`](../exploratory/) and `/home/claude/belief-budget/` is the root of this repository.

What I read: PREREG.md Addenda P, Q and R; OUTCOMES.md from "Does the recipe decide what a too-small toy model keeps?"
to the end, including "Bottom line after the review"; DECISIONS.md D60-D64; the code (`experiments/instability.py`,
`experiments/chaos.py`, `beliefbudget/ctrain.py` and the trainer and sampler in `ctrain.c`, `pythia/forecast.py`,
`pythia/bottomline.py`, `pythia/phase4.py`, `pythia/rules.py`, `/home/claude/scratch/forecast_explore.py`).

What I did: I recomputed every number below from the saved runs and losses. Scratch code is in
`/home/claude/review2_scratch/`: `inst1-7.py` (contest), `chaos1-3.py` (learning-rate grid), `fc1-6.py` (forecast),
`bl1-6.py` (bottom line). I also ran two small new toy checks there, `chaos_extra.py` and `contest_lr.py` (results in
sections 2.6 and 1.6). I did not download anything or change the repository.

All of the frozen numbers reproduce exactly: P (agreements, chance, replays), Q (every ratio in `chaos.json`), R
(skill -0.290 / -0.304, correlation 0.234, ceiling 0.482 / 0.467, AUC 0.672) and the bottom line (all shares in
`bottomline.json`). So the arithmetic is right. The problems are in what the numbers are said to mean.

Severity labels: **serious** = the sentence as written is wrong or contradicted by the project's own data;
**moderate** = the number is right but the wording claims more than it shows; **minor** = should be fixed, does
not change the conclusion.

---

## 1. Toy contest (Addendum P)

Claim: "Where a one-dimensional stream must keep one of two beliefs, the starting weights alone decide which. With
one bit of one starting weight flipped, all 72 runs kept the same belief as before; with another data stream, also
all 72; with other starting weights, agreement fell to chance (0.42-0.71, against 0.56-0.67 expected from the split
alone). The winner is already ahead at the first check, after 250 of 7,000 steps."

**Do the variants change only one thing? Yes.** `Trainer` draws the starting weights from `init(10000+seed)` and the
data from `SeedSequence([seed, 987])`, and nothing else in these runs is random (`channel=False`, so no noise
draws; the evaluation set is fixed, seed 12345). `flip` changes one bit of one weight, `other_data` replaces only
the data stream (`[seed+1000, 987]`, which no base run uses), and `other_init` replaces only the weights
(`11000+seed`, which no base run uses). The replays are bit-identical (md5 of the final weights, 12 of 12). This
part of the design is sound.

**Does the 0.5 threshold hide mixed outcomes? No.** In all 300 runs the kept belief has retention at least 0.776 and
the dropped one at most 0.068, with no "both" or "none". The outcome is cleanly two-valued.

### 1.1 "All 72 runs" is about 24 independent starting points, not 72 (moderate)
The three conditions use the same model shape (V = 4, d = 1), so seed s starts from **the same weights** in hard
r = 1, hard r = 2 and plain r = 1. They also use **the same random number stream**: the C sampler draws a fixed
number of uniforms per token, and r only moves the fast belief's emission threshold (u = 0.178 at r = 1, 0.238 at
r = 2). Hard r = 1 and hard r = 2 therefore see the same hidden states and about 94% identical training tokens. The
flipped weight and the other data stream are also the same per seed in all three conditions. As a result:
- the base runs of hard r = 1 and hard r = 2 keep the same belief in 23 of 24 seeds;
- the kept belief is the same in all three conditions in 18 of 24 seeds, against about 10 expected if the
  conditions were independent. (OUTCOMES says 17 of 24. I get 18 from `runs_instability.jsonl`.)

So "all 72" is closer to 24 starting points, each tested on three closely related processes. Counted per seed, 0 of
24 gives a 95% upper bound of about 12% on the share of seeds whose belief a new data stream would change. Counted
as 72 independent runs it would be about 4%, which overstates the precision. P1 pools r = 1 and r = 2 as if they
were two experiments, but they are nearly the same experiment twice.

### 1.2 The one-bit test is weaker than "one bit of one starting weight" suggests (moderate)
The weight index comes from `default_rng(seed+55)`, so seed s flips the same weight in all three conditions.
- In **6 of 72** flip runs the final weights are bit-identical to the base run: the flip vanished (seeds 608 at
  hard r = 2, 615 at hard r = 1 and plain, and 619 in all three).
- In **14 of 72** the flip changed neither belief's retention by any amount, at any of the six checks: seeds 602,
  604 and 619 in all three conditions, plus 608 (hard r = 2), 609 (hard r = 2), 615 (hard r = 1 and plain) and
  616 (hard r = 2). These 14 runs are replays, not perturbation tests.
- In 11 of 24 seeds the flipped weight is a relative-position bias, several of them so negative (-25.1, -14.7,
  -10.3, -7.0, -6.0) that their position gets essentially no attention.

In the runs where the flip did act, it grew from about 1e-6 to 1e-5 in retention at step 250 to about 1e-4 at step
1,000 (median), then shrank to about 1e-5 by the end. That is far below anything that could change a contest that
is already settled by step 250 (1.4). The test shows that training does not amplify a 1e-7 nudge to order 1 in 250
steps, and it shows this for 58 runs, not 72.

### 1.3 "Fell to chance" uses the wrong chance level and is weakly tested (minor to moderate)
`analyse` computes chance as the sum of p_k^2 from the base runs' split alone. The other-start runs have their own
split (hard r = 1: 22 fast / 2 slow, against 19 / 5 in the base runs). The agreement expected if the two outcomes
are independent is the sum of p_base,k * p_other,k. A permutation test (base of seed i against other-start of seed
j, for i not equal to j) gives the same answer:

| condition | agreement | chance (base split, as reported) | chance (both splits) | 95% interval for the agreement |
| --- | --- | --- | --- | --- |
| hard r = 1 | 0.708 | 0.670 | 0.743 | [0.49, 0.87] |
| hard r = 2 | 0.625 | 0.625 | 0.646 | [0.41, 0.81] |
| plain r = 1 | 0.417 | 0.556 | 0.556 | [0.22, 0.63] |

So the expected range is 0.56-0.74, not 0.56-0.67. The observed agreements are consistent with chance; for plain,
the chance of agreement this low given the splits is 0.14. But with 24 seeds the intervals are about ±0.2, and P3's
"within 0.15" would also have passed an agreement of 0.82 at hard r = 1. P3 cannot tell "at chance" from "much of
the outcome is shared through the data stream". That is not fatal, because P1 tests the data directly. But "fell
to chance" should read "is consistent with chance", and the range should be corrected.

### 1.4 "Already ahead at the first check" understates it: the contest is over by step 250 (minor, changes the reading)
At step 250 the gap between the winner's and the loser's retention has a median of 0.89-0.98 across the three
conditions (minimum 0.37-0.48), and the loser is already near 0. The belief ahead at step 250 is the one kept at the
end in all 288 runs of all variants, not only the 72 base runs. So the choice is made within the first 250 steps, of
which 100 are warm-up, and the checks cannot show when or how. "Ahead" suggests a race that is still on.

### 1.5 "Alone" holds only at the default learning rate and only for this contest (moderate)
- Addendum Q shows that one bit does decide at 8 times the default rate (2 of 6 narrow seeds; section 2.1). The
  contest itself was tested only at the default rate, so "alone" needs "at the default learning rate".
- The project's own Q runs contradict any wider reading. In the 4-belief process at d = 3 and the **default** rate,
  another data stream changed how the three dimensions are shared in 1 of 6 seeds: seed 901 moves from
  retention (0.69, 0.69) to (0.80, 0.52), a disagreement of 0.125 nats^2, 0.65 of an unrelated pair. At 2 times the
  default it changes 2 of 6 seeds. At d = 8 and the default rate, another data stream gives 0.65 of an unrelated
  pair's per-token disagreement. So "the start decides, the data does not" is a property of the one-dimensional
  contest, which is one discrete choice settled within 250 steps. It is not a property of toy training. D61's
  contrast between a toy where the start decides and Pythia where neither does should be limited to that.
- The other data stream did act: final retentions moved by a median of 2.5e-4, and by up to 0.065-0.12 in single
  seeds. They just never crossed 0.5.

### 1.6 Scratch check: the contest at higher learning rates
`contest_lr.py` repeats hard r = 1 (24 seeds; base, flip, other data) at 4 and 8 times the default peak rate.
Results: **CONTEST_LR_RESULT**

**Alternative explanation that fits the same numbers.** With 64 x 32 tokens per batch, the gradients in the first
few hundred steps are close to the full-data gradient, so early training is close to deterministic gradient flow
from the starting point. Each start falls into one of two basins within 250 steps, and the gradient noise is too
small to move it across the boundary. This is the same as "the start decides" for this setting, but it predicts
that the result breaks when noise or step size grows. Section 1.6 tests that.

**Single check that would settle the wording.** Five more data streams per seed for hard r = 1 (about 120 runs of
6 s each). If all agree, the per-seed upper bound falls to about 2.5%. Together with 1.6 this would fix the scope
of "alone".

---

## 2. Toy learning-rate grid (Addendum Q)

Claim: "a one-bit change at the start leaves almost no trace at the default learning rate (0.04 of unrelated runs'
disagreement or less, at both widths). At eight times the default, the one-bit twin ends 0.31 (narrow) and 0.38
(wide) as different as an unrelated run, and another data stream 0.44 and 0.83; the wide model is already at 0.37 at
four times. A wide enough toy model ... every seed ends near the same predictor, with disagreements 25-60 times
smaller."

### 2.1 The narrow model's 0.31 is 2 seeds of 6 changing configuration, not a graded 0.31 (serious for the wording)
One-bit disagreement per seed at d = 3 and 8 times the default (nats^2; unrelated pairs about 0.19): 0.231, 0.0055,
0.0025, 0.119, 0.0046, 0.0006.
- Seed 900's twin moved from retention (0.70, 0.65) to (0.79, 0.55).
- Seed 903's twin has the same retention (0.80, 0.56) but different per-token losses, ending in a symmetric
  alternative way of merging states. The other-data runs show the same pattern.
- The other four twins stay within 0.03 of an unrelated pair.
- The median-seed ratio is 0.027. The seed-bootstrap 95% interval of the mean ratio is [0.014, 0.72].

"Ends 0.31 as different as an unrelated run" describes a two-valued outcome as a graded one. It should say "in 2
of 6 seeds the one-bit twin ended in a different configuration".

The same holds for the d = 3 unrelated baseline. Narrow models land in one of a few configurations, some
symmetric, with identical retention. Pairs of unrelated runs range from 0.003 (same configuration) to 0.27 nats^2.

### 2.2 Comparing widths by ratio is a denominator effect (moderate)
Absolute one-bit disagreement (nats^2), by peak rate 0.5, 1, 2, 4 and 8 times the default:
- d = 3: 6.6e-5, 5.5e-5, 7.9e-4, 1.3e-3, 6.1e-2
- d = 8: 7.8e-5, 1.2e-4, 4.4e-4, 1.3e-3, 1.9e-3

Up to 4 times the default, the one-bit trace has the same absolute size at both widths, about 0.05 nats RMS per
token at 4 times. The ratios differ about 50-fold (0.008 against 0.39 at 4 times) only because unrelated narrow
runs differ about 50 times more. "The wide model is already at 0.37 at four times" therefore does not show that the
wide model is more sensitive. In the same way, the d = 8 ratio at the default rate (0.042) is 140 times the d = 3
ratio (0.0003), but the absolute trace is only about 2 times larger. "Almost no trace" is fair in absolute terms
(about 0.015 nats RMS per token) at both widths.

### 2.3 The baseline: neighbouring pairs, small d = 8 denominators, precision (minor; checked)
- All 15 seed pairs instead of the 5 neighbouring ones change little. One-bit ratios at 8 times become 0.32 (d = 3)
  and 0.40 (d = 8); at 4 times, 0.008 and 0.39. Other-data ratios at 8 times become 0.46 and 0.88.
- The d = 8 denominators (0.0029-0.0084 nats^2, about 0.08-0.13 nats RMS per token) are not dominated by noise or
  float precision. Float32 resolution at a loss of 3.35 is about 2e-7 nats, and the smallest one-bit disagreement
  in the grid is 1.4e-6 nats^2 (about 2e-3 nats RMS). At d = 8 and the default rate, the 15 unrelated pairs range
  from 0.0022 to 0.0037, so the mean is known to about ±7%. The d = 8 ratios are tight under seed resampling
  (4 times: [0.31, 0.46]; 8 times: [0.30, 0.58]).
- Note what the d = 8 disagreement is about: every d = 8 model keeps 97-99% of the information, so the ratios
  describe which tokens carry the last 1-3% of excess loss. That is a different regime from Pythia's, where runs
  are far from optimal.

### 2.4 Q2 at exactly 0.9 (minor; pass by the letter, weak in substance)
The d = 3 ranks are [1, 0, 2, 3, 4], so Spearman's rho = 1 - 6*2/120 = 0.9 exactly. 0.8999999999999998 is a float
artefact, and "at least 0.9" is met. Saying so in a note is right. But the frozen code is the frozen procedure, and
it printed "fail". The table should say "met at the boundary; frozen code printed fail" rather than plain "pass".

In substance, at d = 3 the one-bit ratio is flat from 0.5 to 1 times the default (0.00035, 0.00029: the order of
these two is noise). It stays at 0.008 or less up to 4 times, and 77% of the 2-times value comes from one seed
(900). It then jumps at 8 times through 2 seeds. Under seed resampling the rank test still passes 93% of the time,
because 8 times is always highest. But the "rise" is a threshold in 2 of 6 seeds, not a graded rise.

### 2.5 "25-60 times smaller" (minor)
The ratio of narrow to wide unrelated disagreement, by peak rate 0.5, 1, 2, 4 and 8 times the default, is 24, 66,
53, 58 and 40 with neighbouring pairs, or 21, 60, 61, 50 and 40 with all 15 pairs. "About 20-65 times" is accurate.

### 2.6 "The learning rate is one switch": rate, lr-time, or noise? (moderate)
The grid changes only the peak rate at a fixed 5,000 steps and batch 64. At least two other variables change with
it:
- (a) **lr-time**, the rate times the number of steps. A run at 8 times the rate for 5,000 steps covers the same
  lr-time as the default rate for 40,000 steps. A perturbation that grows at a fixed rate per unit of lr-time would
  give exactly this pattern.
- (b) **gradient-noise temperature**, the rate divided by the batch size. "A higher rate simply makes training
  noisier" in this sense could create sensitivity through noise-driven crossings between configurations, even
  though the base run and the twin share the data.

The other-data ratio also rises with the rate (d = 8: 0.44 to 0.83; d = 3: 0.04 to 0.44), which fits either (a) or
(b). I ran both checks at d = 8, seeds 900-905, base and twin (`chaos_extra.py`):

**CHAOS_EXTRA_RESULT**

---

## 3. Forecasting (Addendum R)

Claim: "Learned first runs backwards, not forwards ... A straight-line extrapolation of each token along the small
models' best states did worse than simply copying the 160m (skill -0.29) ... the 160m's own late training points
slightly the wrong way (correlation -0.07 with the 410m's further gains). The other 410m run, used as a forecast,
reaches +0.48. A small model is a larger model's past; its own trends do not show what the larger model learns
next."

The frozen failures of R1-R3 stand: I reproduce skill -0.290 and -0.304, and R3 at 0.234. The interpretation does
not stand.

### 3.1 The "-0.07" and "0.08" are regression-to-the-mean artefacts (serious)
In `forecast_explore.py`, the predictor (the 160m's change from step 16,000 to 100,000, or the 70m-to-160m step)
and the outcome (the 410m minus the 160m at step 100,000) both contain **the same 160m checkpoint at step 100,000**
(both runs averaged), with opposite signs. Any checkpoint-specific noise in it therefore pushes the correlation
negative. Per-checkpoint noise in these runs is large: the two 160m runs' per-token changes from 16k to 100k
correlate only 0.13 with each other.

Remove the shared term by taking the predictor from one 160m run and the baseline from the other (the original
and seed-1 runs share nothing):

| predictor | as reported (shared checkpoint) | no shared run | after correcting for unreliability on both sides |
| --- | --- | --- | --- |
| 160m own change, 16k to 100k | -0.068 / -0.076 | +0.105 to +0.133 | about +0.50 |
| 160m own change, (8k, 16k) to the mean of (64k, 100k, 143k) | - | +0.17 to +0.20 | - |
| 70m to 160m step, single checkpoints | +0.084 / +0.071 | +0.175 to +0.225 | about +0.45 |
| 70m to 160m step, mean of 64k, 100k and 143k | - | +0.23 to +0.26 | about +0.46 |

(Ranges are over both directions of the run swap and both 410m targets; `fc2.py` and `fc5.py`.)

The correction uses reliabilities that are themselves measured: across the two runs, the size step reproduces at
0.43-0.54, the 160m's own late change at 0.13, and the 410m's further gain over an independent 160m run at
0.46-0.54. So small models' per-token trends point **the right way**: weakly as measured, and moderately once run
noise is allowed for. "Points slightly the wrong way" is wrong.

### 3.2 The forecast fails on its size, not its direction (serious for the reading)
For a forecast whose predicted improvement v has correlation rho with the actual improvement u, and an RMS of
a times that of u, skill = 2*rho*a - a^2. Here rho = 0.234 and a = 0.730 / 0.889 = 0.82, so skill =
0.384 - 0.674 = -0.29. With rho = 0.23, any a above 0.47 gives negative skill.

Extrapolating per-token lines 0.55 nats beyond the states' mean, and 0.30 nats beyond the best state, nearly doubles
the forecast's size relative to what its correlation supports. Shrinking it, with the factor (0.28-0.29) chosen on
the **other** 410m run so that no target information is used, gives skill **+0.055 and +0.052**. That is still short
of R1's 0.10, but positive. Note that OUTCOMES' "shrinking either forecast does not make the skill positive" refers
to the two exploratory forecasts, which carry the shared-checkpoint artefact. It is not true of the frozen forecast.

To be fair to the conclusion: a fully target-free forecast (the size step, shrunk by its own between-run reliability,
with its size taken from the mean losses) still scores -0.12. And no version I tried gets past about +0.06, even
with its size tuned on a 410m run. "Token-level forecasting from two runs per size does not beat copying the 160m"
is therefore supported. "Their trends do not show what comes next" is not.

### 3.3 Was the design set up to fail? (moderate)
- The "small models' best states" are 10 70m states (steps 16k-143k) and 14 160m states (steps 4k-143k, including
  the early 4k and 8k states and the slumping 143k ones). None are from the 14m or the 31m (all above 3.0). The
  line mixes training progress within the 160m with the difference between sizes, over a mean-loss range of only
  0.47 nats, and is read 0.55 nats from its centre.
- The slump is not the cause. Leaving out the 160m's 143k states and the 70m original's 100k and 143k states gives
  skill -0.335 and -0.353; using only 160m states gives -0.41.
- The design ignores that most per-token change in these states is run noise (3.1) and makes no correction for it.
  The predictions were frozen in advance, so the failure is honest. But it is a failure of a noise-blind straight
  line, not evidence about where the direction points.

### 3.4 The "ceiling" is misdescribed (moderate)
OUTCOMES calls the other 410m run's 0.48 "the most any forecast could hope for given run noise". That is wrong. The
other run carries its own run noise, so its error variance is about twice the target's own noise. A perfect forecast
of the 410m's expected per-token loss would reach about 1 - (1 - 0.48)/2 = **0.74** (0.73 for the seed-1 target).
The 410m's run noise is sigma^2 = 0.205 nats^2 per token on these tokens, against a baseline error of 0.79. Also,
the frozen baseline is not the best "copy the 160m": the mean of the 160m's 64k, 100k and 143k states, over both
runs, already beats it by +0.03-0.04.

### 3.5 Selecting tokens on the target (minor; checked, not material)
The token mask requires gains above 1 nat in both 410m runs, so it selects on the targets. Using all tokens
(document 37 out) or a mask defined by the 160m gives the same picture: skill -0.296 or -0.294, R3 correlation 0.22
or 0.27, clean size-step correlation 0.24 or 0.28.

### 3.6 "Learned first runs backwards, not forwards" (serious)
The backward test (Addendum I's path share) compares a small model with an actual, observed 410m state at the same
mean loss, which is interpolation. The forward test extrapolates noisy per-token lines beyond any observed state.
The asymmetry in the results is at least partly built into the two designs. Measured without the shared-checkpoint
artefact, the forward direction exists (3.1). The fair summary: "small models' per-token trends point the right way
(r = 0.1-0.26 as measured, about 0.45-0.5 after correcting for run noise), but with two runs per size they are too
noisy to forecast individual tokens better than copying the 160m".

**Single extra check.** Repeat the R forecast with predictor and baseline from different runs (fit on the original
runs, baseline and evaluation against seed 1, and the reverse), with its size chosen on the other 410m run. This is
mostly done in `fc3.py` and `fc4.py`: best-size skill +0.045 to +0.06 cross-run, positive in all four cases. It would
show directly that the sign is right and the size is the problem.

---

## 4. Bottom line (`pythia/bottomline.py`)

Claim: "With extreme losses capped and document 37 left out, the part of the departure that both runs share is 7-8%
of the baseline's error, the part they do not share 18-55% ... of the part of a small model's errors that a rerun
would reproduce, being early explains 84-91% and its size the remaining 9-16%. Two runs of any size share 95-96% of
the variation in their per-token losses."

All numbers reproduce. Two checks came out in the report's favour:
- The mean offsets of the residuals on the masked tokens are negligible (mean offset squared / null < 0.001), so
  mixing a centred covariance with uncentred squares does no harm.
- An affine rescaling of the 410m's *final* losses (a + b times the final loss, fitted per run) removes only 0.2-0.6%
  of the baseline's error, against 38-74% for the path. So the path share is not just "uniformly worse in proportion
  to difficulty".

### 4.1 "95-96% shared" is mostly token difficulty (moderate)
In the same metric (covariance over the mean of the two variances, on the same tokens), runs of **different**
sizes also share most of the per-token variation:

| pair | shared share |
| --- | --- |
| 160m and 410m | 0.914 |
| 70m and 410m | 0.841 |
| 14m and 160m | 0.815 |
| 410m at step 2,000 and the 410m final | 0.815 |
| 14m and 410m | 0.735 |
| unigram and 410m | 0.401 |

The informative number is how much of the *departure from the path* two runs share: the correlation of their
residuals, 0.32 (14m), 0.21 (31m), 0.18 (70m) and 0.12 (160m). That figure is already in `bottomline.json` as
`corr_runs`. As written, the sentence invites the reading "two runs are nearly the same", while two runs of the 160m
differ from each other about half as much as a 160m differs from a 410m (unshared 4.5% against 8.6%).

### 4.2 "The part they do not share" includes the 410m reference's own noise (moderate)
The residuals pair run 0 with 410m path 0 and run 1 with path 1. Their unshared part therefore contains the noise of
the two **410m paths** as well as that of the two small-model runs. Split, as shares of the baseline's error (half
the variance of the difference between the two small-model runs, and between the two 410m path states at the
matched loss; the two add up to the reported noise within 0.03):

| model | reported noise | small-model runs | 410m path |
| --- | --- | --- | --- |
| 14m | 0.180 | 0.121 | 0.066 |
| 31m | 0.241 | 0.143 | 0.099 |
| 70m | 0.334 | 0.193 | 0.151 |
| 160m | 0.551 | 0.298 | 0.258 |

So the small model's own run-to-run part is 12-30% of the baseline's error, not 18-55%. For the 160m, almost half
of the "part they do not share" is the 410m reference's own noise.

### 4.3 "Being early explains 84-91% and its size the remaining 9-16%" depends on the anchor and on the path's resolution (serious for the 160m, moderate overall)
- **The 410m's noise placement** barely matters for this ratio. The baseline's extra run noise
  (sigma_rho^2 - sigma_pi^2, between -0.05 and -0.10 nats^2) moves it only from 0.84-0.91 to 0.86-0.92.
- **The anchor matters.** The ratio is "the share of the small model's reproducible distance *from the 410m final*
  that the 410m's path covers". The systematic departure is fixed in nats^2, so the percentage grows with the
  distance to the anchor. With the 410m at steps 16k, 32k, 64k and 143k as the anchor, the 160m's share is 0.51,
  0.70, 0.79 and 0.84. The 14m-70m are stable (0.82-0.91). So the 160m's 84% is a property of the chosen anchor.
- **The path's resolution matters for the 14m and 31m.** Their matched points fall between the 410m's checkpoints
  at 1,000 and 2,000 steps, its fastest-changing stretch, and the path state there is a linear interpolation. With
  the nearest checkpoint instead, the 14m's systematic share rises from 0.084 to 0.139 and its early share falls from
  0.90 to 0.82. Interpolating the 410m at step 2,000 from steps 1,000 and 3,000 gives a shared (path-0 and path-1)
  error of 0.117 nats^2, against the 14m's whole systematic departure of 0.355. Part of the "size" share can
  therefore be interpolation error that both paths make alike. After step 2,000 that error is negligible
  (0.009 nats^2 or less).
- **"Its size" is a label, not a finding.** The systematic part is "a reproducible departure from the 410m's own path
  at the same mean loss". Besides size (width, depth), it contains:
  - the learning-rate phase: the small models' final states are at the end of their cosine decay, while the matched
    410m states are at steps 1k-16k, near peak learning rate;
  - path-interpolation error;
  - the choice to match on mean loss over all tokens.

  The review already found that the 160m's systematic part grows by a third after step 100,000, which is during
  annealing (and the slump).

### 4.4 The cap (minor; checked, immaterial)
Caps of 10, 15 and 20 nats give the same shares within 0.02 for every model. Only the uncapped 160m moves (path
0.345, systematic 0.098, early share 0.78), because of one token at 105 nats. Document 37 matters more than the cap:
with it, the 70m's systematic share is 0.134 instead of 0.072.

### 4.5 "7-8%" (minor)
The shares are 0.084, 0.065, 0.072 and 0.072, so "6.5-8.4%". At the 160m's step 100,000 it is 0.053.

**Single extra check.** Report the systematic departure in nats^2 (0.36, 0.19, 0.14, 0.07) together with the
residual correlation of the two runs, and give the early share with at least two anchors. That removes both the
anchor dependence and the "size" label. Optionally, also compute the split for a non-annealed small-model state, the
160m at step 64,000 against its own matched point, to see how much of the "size" part is annealing.

---

## Summary of the most serious problems

1. **R's exploratory "the 160m's own late training points slightly the wrong way (-0.07)" is a regression-to-the-mean
   artefact.** The same 160m checkpoint enters both the predictor and the outcome, with opposite signs. With no
   shared checkpoint, the correlation is +0.11 to +0.20, and the 70m-to-160m step +0.18 to +0.26 (about +0.45 to +0.5
   after correcting for run noise). The conclusion built on it, "learned first runs backwards, not forwards; trends do
   not show what the larger model learns next", is not supported.
2. **R's negative skill comes from the forecast's size, not its direction.** The frozen forecast's improvement
   correlates +0.23 with the truth, but its size is 0.82 of the actual improvement's, and skill = 2*rho*a - a^2 =
   -0.29. Shrunk by a factor chosen on the other 410m run, it scores +0.05. The 0.48 "ceiling" is not a ceiling: a
   perfect forecast would reach about 0.74.
3. **Q's narrow "0.31 as different as an unrelated run" is 2 of 6 seeds changing configuration** (median-seed ratio
   0.027, seed-bootstrap interval [0.01, 0.72]). The cross-width contrast ("the wide model is already at 0.37 at four
   times") is a denominator effect: in absolute terms the one-bit trace is the same at both widths up to 4 times.
4. **P's "the starting weights alone decide" holds only for the one-dimensional contest at the default rate.** In the
   project's own Q runs, another data stream changes the narrow 4-belief model's outcome in 1 of 6 seeds at the
   default rate. "All 72" is about 24 starting points: same weights and same random stream in all three conditions,
   23 of 24 identical between r = 1 and r = 2. And 14 of the 72 one-bit runs were not perturbed at all.
5. **The bottom line's "being early explains 84-91%, its size 9-16%" depends on the anchor** (160m: 0.51-0.84 for
   anchors from 16k to 143k). "Size" is a label for any reproducible departure from the 410m path, including
   annealing and interpolation error. The "part they do not share 18-55%" contains the 410m reference's own noise
   (7-26 points). "95-96% shared" is mostly token difficulty: a 160m and a 410m share 91%.

## Sentences that should not stay in the report as written

1. "Where a one-dimensional stream must keep one of two beliefs, the starting weights alone decide which."
   → "In the one-dimensional contest at the default learning rate, the starting weights decide which belief is kept;
   another data stream never changed it in 24 starting points (each tested on three related processes)." Then the
   result of 1.6.
2. "With one bit of one starting weight flipped, all 72 runs kept the same belief as before; with another data
   stream, also all 72" → give it per starting point (24 of 24), and say that 14 of the 72 one-bit runs never
   changed the model's predictions at all.
3. "with other starting weights, agreement fell to chance (0.42-0.71, against 0.56-0.67 expected from the split
   alone)" → "...agreement was consistent with chance (0.42-0.71, against 0.56-0.74 expected from the two splits;
   24 seeds, intervals about ±0.2)".
4. "The winner is already ahead at the first check, after 250 of 7,000 steps." → "The contest is already decided by
   the first check, after 250 of 7,000 steps (median retention gap 0.9)."
5. "At eight times the default, the one-bit twin ends 0.31 (narrow) ... as different as an unrelated run" → "At
   eight times the default, the narrow model's one-bit twin ended in a different configuration in 2 of 6 seeds; the
   wide model's twin ends 0.38 as different as an unrelated run."
6. "the wide model is already at 0.37 at four times" (as a contrast with the narrow model) → give absolute values,
   or say that the absolute one-bit trace is the same at both widths up to four times.
7. "with disagreements 25-60 times smaller" → "about 20-65 times smaller".
8. Q2 marked "pass" → "met at the boundary (0.90); the frozen code printed fail".
9. Any sentence that the learning rate itself is "the switch": see 2.6 for what the scratch check supports.
10. "Learned first runs backwards, not forwards." → delete, or "Learned first describes small models as a larger
    model's past much better than it forecasts the larger model's future token by token."
11. "the 160m's own late training points slightly the wrong way (correlation -0.07 with the 410m's further gains)"
    → delete. It is an artefact. Replace with the cross-run figures: +0.11 to +0.20 for its own late training,
    +0.18 to +0.26 for the 70m-to-160m step.
12. "A small model is a larger model's past; its own trends do not show what the larger model learns next." →
    "Small models' per-token trends point the right way, but too weakly and noisily (two runs per size) for a
    token-level forecast to beat copying the 160m."
13. "(the most any forecast could hope for given run noise)" for 0.48 (OUTCOMES) → "another 410m run reaches 0.48;
    a perfect forecast of the expected 410m would reach about 0.74".
14. "Shrinking either forecast does not make the skill positive" (OUTCOMES) → say that it refers to the two
    exploratory forecasts, and that the frozen forecast reaches +0.05 when shrunk by a factor chosen on the other
    410m run.
15. "the part they do not share 18-55%" → "the part they do not share is 18-55%, of which the small models' own
    run-to-run part is 12-30% and the 410m reference's own noise the rest".
16. "of the part of a small model's errors that a rerun would reproduce, being early explains 84-91% and its size the
    remaining 9-16%" → "measured from the 410m's final state, the 410m's own path covers 84-91% of the reproducible
    distance (for the 160m this falls to 51-79% with an earlier 410m state as anchor); a reproducible departure from
    the path of 0.07-0.36 nats^2 remains, which includes but is not shown to be an effect of size".
17. "Two runs of any size share 95-96% of the variation in their per-token losses." → keep only with the reference
    points ("a 160m and a 410m share 91%, a 14m and a 410m 74%") and the residual correlation (0.12-0.32).
18. "17 of 24 seeds identical in all three" (OUTCOMES) → 18 of 24 by my count from `runs_instability.jsonl`.
