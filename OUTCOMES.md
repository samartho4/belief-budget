# What happened to every prediction

Wording and pass marks are in `PREREG.md`. Numbers are recomputed by `experiments/score.py`, `probe.py`,
`grouping.py`, `one_filter.py`, `robust.py`, `gpt2.py` and `register.py` from `results/`.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| H0 wide models are sufficient | pass | 99.0% retained on average, worst 98.0% (48 models) |
| H1 best d-number code beats every rival by 1.5x | **fail** | code 0.083; learned first 0.097 (1.2x); all others 0.178 or more |
| H2 total retained information | pass | 0.029 below the ideal on average, never above it |
| H3 one dimension keeps the 2-way belief | mostly | 4 of 5 models |
| H3 rate-distortion error under noise at most 0.12 | **fail** | 0.144; equal shares 0.063 |
| H3 rate-distortion fails with few dimensions | pass | 0.46 against 0.07 |
| H4 sharing needs similar memory (1-number stream) | pass | index 0.86 at equal memory, 0.11 and 0.00 at 12-fold and 23-fold |
| H4 8-number stream, rank-1 read-out shares throughout | pass | index 0.94 to 0.97 |
| H4b slow pairs with slow, fast with fast | pass | 7 of 7 models that kept all four beliefs (of 16) |
| H5 easy beliefs: the more valuable one is kept in 90% | **partly** | 100%, 92% at ratios 0.5, 0.7; 83% at 1.5; 100% from 2 |
| H5 hard belief lost in over half at ratio 2 | pass | 7 of 12 (replication: 14 of 16) |
| H5 head start rescues it in 90% | pass | 12 of 12 (replication: 15 of 16) |
| H6 error at least doubles with hard beliefs | pass | 0.331 against 0.083 |
| H7 mixture probe above 0.9, true beliefs below 0.7 | pass for the final stream | 0.99 and 0.49; with all layers, 5 of 23 models exceed 0.7 |
| H8 old register bits below 0.1 | **fail** | 0.18 and 0.23 (untrained network: 0.72 and 0.84) |
| B a 48-bit register falls below 0.1 with 98% correct | **fail** | 0.25, 86% correct |
| C1 equal-memory pairs share despite a head start | **fail** | 0 of 16 |
| C2 wide stream learns the hard belief after the same head start | pass | 12 of 12 |
| C3 extra layers beat the one-filter limit | pass, in a minority | seeds with any case: 0 of 20, 6 of 20, 7 of 20 for 1, 2, 3 layers; position-only attention 0, 2, 2 of 12 |
| D1 sharing collapses when memories are changed | pass | 60 of 63 at 3.4-fold or more; control intact in 21 of 21 |
| D2 natural head starts are too short to lock | pass | at most 7 steps, against about 200 |
| E1 GPT-2 style: 2-way belief first at the smallest width | **fail** | 1 of 3 (11 of 15 over all widths) |
| E2 GPT-2 style: learned first at under half the error | pass | 0.068 against 0.472 |

Not frozen in advance: the eight-belief theory values (left out of the predictions file by oversight), the
depth check, the longer noisy runs, and everything marked exploratory in `experiments/run.py`.

# Pythia (Addenda F and G)

Wording and pass marks in `PREREG.md`; numbers recomputed by `pythia/analyse.py` from `results/pythia/`.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| F1 learned first scores highest, 1.5x the best rival for 14m-70m | pass | learned first: 14m 0.74, 31m 0.66, 70m 0.60, 160m 0.28; best rival: 14m equal shares 0.12, 31m equal shares 0.08, 70m equal shares 0.06, 160m equal shares 0.02 |
| F2 earlier-learned third keeps more, in 9 of 10 gain bins | pass | 14m 10 of 10, 31m 10 of 10, 70m 10 of 10, 160m 10 of 10 |
| F3 learned first from the second 410m run within 0.05 | pass | 14m +0.005, 31m -0.007, 70m -0.019, 160m +0.004 |
| F4 best code at the small model's width is 0.2 nats better | **fail** | 14m -1.19, 31m -0.54, 70m 0.14 |
| F5 copyable tokens keep more, in 8 of 10 gain bins | pass | 14m 10 of 10, 31m 10 of 10, 70m 10 of 10, 160m 10 of 10 |
| F6 14m keeps < 30% of the latest third and > 70% of the earliest | **fail** | earliest 90%, middle 86%, latest 60% |

Also reported (fixed in advance, no pass mark):
- Ceiling, a second training run of each small model shifted to the same mean: 0.743, 0.703, 0.648, 0.398 for
  14m, 31m, 70m, 160m. Learned first reaches 1.00, 0.94, 0.92 and 0.70 of it.
- Mean absolute error instead of squared error: learned first 0.56, 0.50, 0.44, 0.29; best rival 0.05 or less.
- Each rule's parameter chosen for least squared error instead of by the mean: same order, learned first 0.75,
  0.67, 0.60, 0.30.
- Share of gain kept, by Pile domain: 0.74-0.80 (14m), 0.81-0.86 (31m), 0.85-0.89 (70m), 0.92-0.95 (160m) across
  nine domains, and higher for DM Mathematics (0.93, 0.96, 0.97, 0.98).

Not planned in advance:
- Resampling the 76 documents instead of the 96 sequences: ratio intervals 5.1-7.4, 6.7-9.9, 8.0-12.9, 8.4-18.4.
- Learning order within gain deciles and word-pair-frequency terciles: early third keeps more in 30 of 30 cells,
  every model.
- Another small model shifted to the same mean, best of the three: 0.68, 0.64, 0.52, -0.005.

After an adversarial review (a separate agent, working only from the saved results; added to `pythia/analyse.py`
as `review` and `other_model_at_matched_loss`):
- The second training run is not a noise ceiling: learned first blends two checkpoints, which averages out
  noise. Nearest single checkpoint instead: 0.61, 0.64, 0.55, 0.25. Noise ceiling assuming independent, equal
  seed noise, (1 + run-to-run score) / 2: 0.87, 0.85, 0.82, 0.70; learned first reaches 0.85, 0.77, 0.72, 0.40 of
  it. The two 160m runs disagree as much as either does with the 410m, so its ceiling means little.
- Partial retention of late tokens is what learned first predicts: on the latest-learned third, small model vs
  410m at the matched step 0.60/0.59, 0.71/0.70, 0.79/0.78, 0.90/0.90. 42% of that third is half-learned by
  step 1,000, before any matched step, so F6's threshold was mis-set.
- The 410m is not special: a smaller model's own checkpoint at the target's mean loss predicts as well or better
  (31m -> 14m 0.76, 70m -> 14m 0.78, 70m -> 31m 0.67).
- Learning order within 10 x 10 cells (gain decile x word-pair-count decile): early third keeps more in 100, 99,
  98, 98 of 100.
- Copying for word pairs never seen in the 31 M counted tokens: 0.93 vs 0.55 (14m), 0.95 vs 0.66, 0.96 vs 0.74,
  0.98 vs 0.87.
- Checked and held: every number in the text, no code bug that changes a conclusion, no regression to the mean,
  no advantage from sharing a data order (all four pairings of the two 410m runs with the two small runs).
- Each small model's own trajectory (exploratory, fixed in advance as "reported whatever happens"): learned first
  predicts the small model at 0.95, 0.94, 0.90, 0.91 at its step 512, and at 0.74, 0.66, 0.60, 0.28 at the end.
  14m levels off from step 4,000; 31m, 70m and 160m drift away steadily, 160m most (0.80 at step 2,000, 0.42 at
  step 100,000, 0.28 at the end, where its loss rises from 2.502 to 2.531).
- Larger models' own checkpoints at a smaller model's mean loss, all pairs: 31m -> 14m 0.76, 70m -> 14m 0.78,
  160m -> 14m 0.77, 70m -> 31m 0.67, 160m -> 31m 0.66, 160m -> 70m 0.60 (410m: 0.74, 0.66, 0.60).
- Precision check repeated at an early checkpoint (410m, step 2,000): bfloat16 linear layers move per-token
  losses by 0.004 nats on average.


# What small language models give up (Addendum H)

Numbers from `pythia/phase3.py` (`results/pythia/outcomes_h.json`); nats per token, 95% intervals from resampling documents.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| H1 late tokens: names, numbers, long-range at least 1.5x | pass | names 3.54x, numbers 1.71x, long-range 3.80x |
| H1 late tokens: function words and word pieces at most 2/3 | **fail** | function words 0.73x, word pieces 2.17x |
| H2 knowledge further from learned first than skills (31m, 70m, 160m) | **fail** | 31m -0.045 [-0.074, +0.003]; 70m -0.032 [-0.064, +0.013]; 160m -0.015 [-0.048, +0.021] |
| H3 long-range tokens further from learned first (all four) | pass | 14m +0.090 [+0.030, +0.166]; 31m +0.168 [+0.063, +0.342]; 70m +0.170 [+0.070, +0.320]; 160m +0.071 [+0.043, +0.092] |
| H4 late training: knowledge drifts up relative to skills (31m, 70m, 160m) | **fail** | 31m -0.026 [-0.095, +0.056]; 70m -0.007 [-0.092, +0.083]; 160m -0.040 [-0.104, +0.019] |
| H5 late training: frequent third drifts down relative to rare third (70m, 160m) | **fail** | 70m -0.097 [-0.203, +0.021]; 160m -0.043 [-0.102, +0.023] |

Also reported:
- Retention by kind matches the learned-first prediction to within 0.03 for every kind and model (e.g. names
  for 14m: 0.60 vs 0.59).
- Context use: cutting the context to 64-127 tokens costs the 14m model 0.81 nats on copied tokens and the
  410m model 0.45.

After seeing the results:
- Long-range tokens are picked with the main 410m run. With learned first from the independent 410m run instead:
  14m +0.022 [-0.019, +0.070]; 31m +0.110 [+0.010, +0.262]; 70m +0.162 [+0.049, +0.274]; 160m +0.066 [+0.035, +0.095]. The 14m part of H3 may come from how the tokens were picked.
- The frequency tilt in late training that H5 predicted for 70m and 160m is clear for 14m (-0.177 [-0.217, -0.091]) and
  31m (-0.331 [-0.414, -0.237]), the two smallest models. For 14m the comparison falls on a fast-changing early stretch of the
  410m path.

After a second adversarial review (all checks recomputed by me):
- One test document is a machine-generated JSON page: 10,647 tokens (11% of the text), 1,497 of the 7,058
  late tokens, 420 of the 7,401 long-range tokens. Without it, numbers are 1.08x as common among late tokens
  (not 1.71x); names 3.57x and long-range 3.81x are unchanged.
- Long-range residual without that page, learned first from the independent 410m run: 14m -0.004 [-0.033,
  +0.030], 31m +0.036 [+0.006, +0.074], 70m +0.078 [+0.036, +0.122], 160m +0.051 [+0.030, +0.074]
  (main run: +0.055, +0.085, +0.097, +0.067, all intervals above 0).
- The shortfall is larger on long-range tokens that appeared earlier in the sequence without the same
  neighbour (raw residual against other non-copy tokens, independent reference: 31m +0.13, 70m +0.20,
  160m +0.15) than on new ones (+0.06, +0.10, +0.01).
- Cost of cutting the context to 64-127 tokens, all tokens with clear gains (no selection): exact repeats
  14m 0.81 / 410m 0.45; tokens seen earlier with another neighbour 0.09 / 0.19; new tokens 0.03 / 0.10.
- Knowledge minus skills upper bounds: +0.003, +0.013, +0.021. Largest retention gap by kind: 0.032 (14m,
  function words), not under 0.03. Other departures from learned first with intervals clear of 0: 160m on exact
  repeats (+0.051), frequency (14m +0.087, 160m -0.072).
- The late-training (drift) results move a lot without the JSON page (70m knowledge minus skills +0.052
  [+0.008, +0.101]); they are not used for any claim.

# Where small models leave the universal path (Addendum I)

Numbers from `pythia/phase4.py` (`results/pythia/outcomes_i.json`). Shares are of the baseline's error (the 410m
final loss plus a constant); each small run is compared with its own independent 410m path; 95% intervals from
resampling documents.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| I1 systematic departure real and 5-30% of the baseline's error (31m, 70m) | pass | 31m 0.098 [0.059, 0.148]; 70m 0.134 [0.067, 0.226] |
| I2 shared across sizes, at least half the within-size agreement (31m x 70m, 70m x 160m) | **fail** | 31m x 70m 0.219 [0.127, 0.324] against 0.30 within (pass); 70m x 160m 0.065 [0.052, 0.075] against 0.16 (fail) |
| I3 systematic variance at the end at least twice that at step 4,000 (31m, 70m, 160m) | **2 of 3** | 31m 0.280 to 0.321 (fail); 70m 0.138 to 0.292 (pass); 160m 0.024 to 0.112 (pass) |
| I4 dimension demand predicts the departure (31m, 70m, 160m) | **1 of 3** | 31m +0.008 [-0.009, +0.022]; 70m +0.019 [-0.009, +0.044]; 160m +0.033 [+0.016, +0.063] |
| I5 frequent tokens depart downwards (replication; 31m, 70m, 160m) | **fail** | upper ends +0.025, +0.026, +0.010 |

Also reported:
- Split of the baseline's error at the end (path / systematic / run noise): 14m 0.745 / 0.075 / 0.180; 31m 0.669 /
  0.098 / 0.233; 70m 0.553 / 0.134 / 0.313; 160m 0.375 / 0.098 / 0.526. The two runs' residuals correlate 0.29,
  0.30, 0.30 and 0.16.
- The systematic share is flat through training for 14m (0.07-0.08 from step 4,000), and grows for 70m (0.044 at
  step 4,000 to 0.134) and 160m (0.011 to 0.098, half of it after step 100,000).

# Do training runs remember what they learned early? (Addendum J)

Numbers from `pythia/phase5.py` (`results/pythia/outcomes_j.json`). Persistence = correlation over tokens between
the run-to-run difference at a step and at the end; 95% intervals from resampling documents.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| J1 persistence at step 4,000 above 0.3 (all four small models) | **fail** | 14m 0.050 [0.033, 0.065]; 31m 0.060 [0.040, 0.072]; 70m 0.064 [0.051, 0.075]; 160m 0.039 [0.026, 0.057] |
| J2 persistence at step 4,000 falls with size | **fail** | 14m minus 160m +0.009 [-0.017, +0.032]; 14m minus 410m +0.029 [+0.005, +0.046]; 3 pairs out of order |
| J3 persistence at 4,000 at least half that at 64,000 (14m, 31m) | **fail** | 14m 0.050 vs 0.441; 31m 0.060 vs 0.349 |

Also reported:
- The difference forms steadily through training: persistence at steps 16,000 / 32,000 / 64,000 / 100,000 is
  0.17 / 0.27 / 0.44 / 0.70 for 14m and 0.14 / 0.23 / 0.35 / 0.64 for 31m; 410m 0.12 / 0.23 / 0.45 at the first
  three.
- Removing each run's position on the path, or the part linear in token difficulty, changes these by at most 0.02.

After seeing the results (exploratory):
- The size of the disagreement (half the variance of the difference) stays roughly constant through training:
  about 0.54 for 14m and 0.47 for 31m from step 2,000 to the end; 0.38 falling to 0.25 for 410m.
- It is carried by content tokens: per token, names 0.94 / 0.89 / 0.48 (14m / 31m / 410m), word pieces
  1.19 / 0.90 / 0.33, other words 0.73 / 0.63 / 0.38, against function words 0.28 / 0.24 / 0.12 and copies
  0.33 / 0.24 / 0.08. All kinds turn over at about the same rate.

# One turnover clock, and a fast part (Addenda L and M)

Numbers from `pythia/turnover.py` (`results/pythia/outcomes_lm.json`). Curve frozen in Addendum L:
persistence = 0.870 exp(-3.29e-5 x), x = learning-rate-weighted steps still to come.

| Prediction | Outcome | Numbers (observed / predicted) |
| --- | --- | --- |
| L1 160m and late 70m values within 0.10 of the curve | **fail (6 of 7)** | 160m 0.060 / 0.083, 0.111 / 0.108, 0.185 / 0.177, 0.327 / 0.401, **0.518 / 0.689** (steps 8k-100k); 70m 0.355 / 0.401, 0.607 / 0.689 (64k, 100k) |
| M1 persistence one thousand steps before the end below 0.95 (14m, 31m) | pass | 14m 0.861; 31m 0.808 |
| M2 values at 120,000 and 133,000 within 0.10 of the curve (14m, 31m) | pass | 14m 0.822 / 0.795, 0.851 / 0.841; 31m 0.740 / 0.795, 0.765 / 0.841 |

Also reported:
- Between steps 120,000 and 142,000 the persistence barely moves (14m 0.82 to 0.86, 31m 0.74 to 0.81) and then
  jumps to 1 at the end: 14% (14m) and 19% (31m) of the final disagreement is made in the last 1,000 steps.
  Averaging each run's per-token losses over its last four checkpoints lowers the disagreement by 11% (14m) and
  13% (31m).
- Refitted on all 47 values: learning-rate-weighted clock rms error 0.045; plain steps 0.085. Plain steps would
  have put persistence at step 120,000 near 0.5.

After seeing the results:
- The one miss, the 160m at step 100,000, falls where both 160m runs get worse (mean loss 2.502 to 2.531 and
  2.474 to 2.502 between step 100,000 and the end): that late slump rewrites more of the difference than the
  clock allows, and is also when the 160m's systematic departure grows most (Addendum I).

# Does the starting point leave a lasting mark? (Addendum K)

Numbers from `pythia/phase6.py` (`results/pythia/outcomes_k.json`). Disagreement = half the variance over tokens
of the difference of two runs' per-token losses; 95% intervals from resampling documents.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| K1 lasting share of the start below 0.10, upper end below 0.20 | pass | -0.142 [-0.367, +0.051]; same-start pairs 0.484, other-start pairs 0.424 |
| K2 at step 2,000, same-start pair disagrees at least 0.8 times as much as other-start pair | **fail** | 0.758 [0.743, 0.773] |
| K3 persistence at step 32,000 within 0.15 between the two pairs | pass | same start 0.149, other start 0.185 |
| L2 (Addendum L) same-start pair on the frozen curve within 0.10 | pass | 0.040 / 0.083, 0.149 / 0.177, 0.328 / 0.401 at steps 8k, 32k, 64k |

Also reported:
- The shared start fades over the first few thousand steps: the same-start pair disagrees 0.11, 0.54, 0.76, 0.89,
  0.94 and 0.93 times as much as the other-start pair at steps 128, 512, 2,000, 8,000, 32,000 and 64,000.
- Without document 37: -0.163. Over all tokens: -0.009.

After seeing the results:
- K1 passes for a poor reason. Weight-seed 1 ends 0.07 nats per token worse than the other five runs (on the
  scored tokens), disagrees with each of them about twice as much (0.52-0.84 against 0.30-0.37), and sits in 3 of
  the 6 same-start pairs but only 2 of the 9 other-start pairs, which makes the estimate negative. At step 100,000
  it is in line with the others (2.485 nats on all tokens, original 2.502); by the end it is 0.10 worse (2.585), a
  late slump three times the original's.
- With every pair that involves it left out: lasting share 0.014 [-0.025, +0.046] (same-start 0.315 over 3 pairs,
  other-start 0.320 over 7). Runs that share a start end up disagreeing as much as runs that do not.

# Runs with the same start and the same data order (Addendum N)

Numbers from `pythia/phase7.py` (`results/pythia/outcomes_n.json`). Change = per-token loss at the later step
minus the earlier one; correlations over tokens with clear gains, document 37 left out.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| N1 weight-seed 2 changes with the original (late: at least 0.3 and 0.15 above seed 1; mid: 0.08 above) | **fail** (mid part passes) | late 0.086 vs 0.019; mid 0.182 vs 0.013 |
| N2 weight-seed 2 changes with weight-seed 1, late, at least 0.3 | **fail** | 0.072 |
| N3 at step 100,000 same-start, same-order pairs disagree at least 0.75 times as much as original vs seed 1 | pass | 0.265 and 0.257 against 0.304 (0.87, 0.85) |

Also reported:
- Between steps 64,000 and 100,000 the three runs that share start and data order change together: original,
  weight-seed 1 and weight-seed 2 correlate 0.16-0.19 pairwise; each correlates 0.01-0.03 with seed 1.
- The late window is dominated by a slump that the original and weight-seed 1 share (0.51) and weight-seed 2 does
  not have (its mean loss on all tokens: 2.464 at step 100,000, 2.470 at the end).
- Disagreement relative to original vs seed 1, at step 64,000: same start and order 0.79-0.82; same start, other
  order (original vs data-seed 1) 0.93.

# How fast runs with the same start and data drift apart (Addendum O)

Ratio = disagreement of original vs weight-seed 2 over that of original vs seed 1, same step (tokens as in
Addendum K). `pythia/phase7.py`.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| O1 below the same-start, other-order pair at every step | pass | 0.054 / 0.111, 0.357 / 0.540, 0.520 / 0.758, 0.707 / 0.892, 0.792 / 0.942 at steps 128, 512, 2k, 8k, 32k |
| O2 below 0.05 at step 128 | **fail** | 0.054 |
| O3 at least 0.6 by step 8,000 | pass | 0.707 |

# Review of Addenda I-O (29 Dec) and what changed

A second agent recomputed everything from the saved losses (`reviews/review_phase4_6.md`, with its scripts in
`reviews/scripts/i_to_o/`). What it found, checked again here, and what this changes:

- **One token.** Token 97,495 (a UTF-8 byte fragment in a GitHub userscript, inside the token mask) has a loss of
  308 nats for weight-seed 1 and 105 for the original at the end (9 for weight-seed 2). It alone made K1's frozen
  estimate negative (-0.142), made weight-seed 1 look twice as different from every run, and made the premise of
  Addendum N (0.51) large: capped at 20 nats it is 0.16. Variance-type numbers below are now given with losses
  capped at 20 nats (only 0-2 tokens per run exceed it) and document 37 left out.
- **Weight-seed runs share the original's data order** as well as its start (Tang et al. 2026 conclude this; the
  co-movement in Addendum N agrees). Addendum K's description ("its own data order") was wrong; its design put one
  same-order pair among the same-start pairs.
- **Corrected comparison** (`phase7.py levels`, capped, doc 37 out; disagreement as a share of other-start
  pairs'; brackets: document resampling; braces: range when any one run is left out):
  - step 64,000: same start, other order 0.93 [0.91, 0.95] {0.93, 0.94}; same start and order 0.82 [0.81, 0.85]
    {0.81, 0.84}
  - step 100,000: same start and order 0.89 [0.87, 0.90] {0.87, 0.91}
  - step 143,000: same start, other order 0.96 [0.95, 0.97] {0.95, 0.97}; same start and order 0.96 [0.94, 0.98]
    {0.92, 1.01}
  So a shared start leaves a small mark at the end (about 4%; a model with a separate effect per run gives about 8%),
  not none, and sharing the data order as well adds nothing by the end.
- **Persistence (J).** For 410m it is 0.020 at step 4,000, not 0.04-0.06. The size of the disagreement is roughly
  constant from step 8,000 for 14m-70m, falls about 20% for 160m and 36% for 410m (0.305 to 0.195). Removing each
  run's position on the path changes the 160m by up to 0.15 (0.518 to 0.372 at step 100,000), not "at most 0.02".
  The main result holds under every check tried (capping, document 37, leaving documents out, a mask chosen from
  other runs, tokens already learned at step 4,000, an averaged end point).
- **Clock (L).** The learning-rate-weighted clock is normalised per model, so it is the same function of the step
  for every size: the collapse across sizes says nothing about the learning rate. A clock in the learning rate
  actually applied fits 2.5 times worse (rms 0.114 against 0.045), so the turnover does not scale with the
  learning rate. A power law in plain steps fits as well as the frozen curve (rms 0.037), and the mean of the sizes
  already seen at the same step predicts the new values as well as the curve did. The sizes agree closely up to
  step 32,000 and spread after it.
- **Fast part (M).** It does not depend on the gap: checkpoints 1,000 and 22,000 steps apart correlate about the
  same (14m 0.86 and 0.83). Each checkpoint carries a component of its own; about three quarters of it comes from
  the PolyPythias seed-1 runs, whose checkpoints move 2-3 times more than the originals'. Those runs also get worse
  after step 32,000 (14m: 3.616 to 3.657 nats; 31m 3.208 to 3.215) while the originals improve.
- **Systematic departure (I).** Without document 37 the systematic share is 0.065 (31m) and 0.072 (70m), half the
  frozen values. The 70m's growth in I3 comes from document 37 (it carries 56% of the 70m's systematic covariance
  at the end). The 160m does grow late, by about a third of its final size after step 100,000 once document 37 and
  28 byte-fragment tokens are left out.
- **Content tokens.** Disagreement climbs with how hard a token is. At equal difficulty, function words are
  disagreed on about half as much as other tokens; the low figure for copies comes from their being easy. Kinds do
  not all turn over at the same pace (persistence at 64k spans up to 0.17 within a size).
- **Late slump.** Lost use of distant text is a quarter (70m, 0.26 [0.10, 0.39]) to a third (160m, 0.34
  [0.14, 0.54]) of the rise, with document 37 left out; with it, both intervals include 0. In the slumping 160m
  runs, 28 byte-fragment tokens blow up at the last checkpoint (original mean loss 3.0 to 6.75, weight-seed 1 2.9
  to 13.8).

# Does the recipe decide what a too-small toy model keeps? (Addendum P)

Numbers from `experiments/instability.py` (`results/instability.json`); 24 seeds per condition. Agreement = share
of seeds where the variant keeps the same belief as the base run.

| Prediction | Outcome | Numbers (hard r = 1, hard r = 2) |
| --- | --- | --- |
| P1 another data stream keeps the same belief in at least 80% of seeds | pass | 1.00, 1.00 |
| P2 one flipped bit keeps the same belief in at least 90% of seeds | pass | 1.00, 1.00 |
| P3 other starting weights agree only at chance (within 0.15) | pass | 0.71 vs chance 0.67; 0.63 vs 0.63 |
| P4 replays bit-for-bit identical | pass | all three conditions |

Also reported:
- Plain contest at r = 1: flip 1.00, other data 1.00, other start 0.42 (chance 0.56).
- In all 72 base runs the belief that is ahead at the first check (step 250 of 7,000) is the one kept at the end.
- Per seed, the kept belief is mostly the same across the three conditions (18 of 24 seeds identical in all
  three; corrected from 17 by the review).

After seeing the results (exploratory): the starting embedding's contrasts alone do not predict the winner (best
threshold 0.79-0.85 correct, against a base rate of 0.67-0.79), so the decision involves more of the starting
weights than the embedding.

# What makes toy training sensitive to a one-bit change? (Addendum Q)

Numbers from `experiments/chaos.py` (`results/chaos.json`). Ratio = disagreement with the base run over that of
two base runs with neighbouring seeds; six seeds per cell; no run diverged.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| Q1 one-bit ratio below 0.05 at the default rate, both widths | pass | d = 3: 0.0003; d = 8: 0.042 |
| Q2 one-bit ratio rises with the rate (rank correlation at least 0.9), both widths | pass, see note | d = 8: 1.0; d = 3: 0.90 |
| Q3 one-bit ratio above 0.3 at the highest rate, at least one width | pass | d = 3: 0.31; d = 8: 0.38 |

Note on Q2: for d = 3 the rank correlation is exactly 0.9 (one swap, between the two lowest values, 0.00035 and
0.00029). The frozen code computed 0.8999999999999998 and printed a fail; the prediction as written ("at least
0.9") is met.

Also reported (one-bit ratio / other-data ratio by peak rate 0.5, 1, 2, 4, 8 times the default):
- d = 3: 0.0003 / 0.04, 0.0003 / 0.13, 0.005 / 0.43, 0.006 / 0.28, 0.31 / 0.44
- d = 8: 0.010 / 0.44, 0.042 / 0.65, 0.14 / 0.66, 0.37 / 0.81, 0.38 / 0.83
- Disagreement of two unrelated runs: about 0.19 nats² at d = 3 (seeds keep different beliefs) and 0.003-0.008 at
  d = 8 (every seed ends near the same predictor).

# Bottom line after the review (exploratory, `pythia/bottomline.py`)

The split of Addendum I recomputed with losses capped at 20 nats and document 37 left out
(`results/pythia/bottomline.json`; 300 document resamples):

| Model | Path | Systematic | Run noise | Being early, share of the reproducible part | Two runs' shared share of per-token variation |
| --- | --- | --- | --- | --- | --- |
| 14m | 0.736 | 0.084 | 0.180 | 0.90 | 0.949 |
| 31m | 0.694 | 0.065 | 0.241 | 0.91 | 0.952 |
| 70m | 0.594 | 0.072 | 0.334 | 0.89 | 0.950 |
| 160m | 0.377 | 0.072 | 0.551 | 0.84 (0.88 at step 100,000) | 0.955 |
| 410m | - | - | - | - | 0.961 |

# Can small models forecast what a larger one will get right? (Addendum R)

Numbers from `pythia/forecast.py` (`results/pythia/outcomes_r.json`). Skill is against the 160m's best state
shifted to the target's mean loss.

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| R1 skill at least 0.10 (original 410m) | **fail** | -0.29 |
| R2 skill at least 0.10 (410m seed 1) | **fail** | -0.30 |
| R3 forecast improvement correlates with the actual at 0.3 or more | **fail** | 0.23 |

Also reported: the other 410m run, used as a forecast, reaches 0.48 and 0.47. (This is not a ceiling, as first
written: that run carries its own noise; a perfect forecast of the expected 410m loss would reach about 0.74.) Ranking the tokens the 410m gets at least 1 nat better (10% of tokens): area under the curve 0.67.

After seeing the results (exploratory, `exploratory/forecast_explore.py`):
- As first written: the 160m's own late training (steps 16,000 to 100,000) correlates -0.07 with what the 410m gains
  beyond it, and the step from 70m to 160m 0.08. **Withdrawn**: the predictor and the outcome shared the same 160m
  checkpoint with opposite signs (regression to the mean). With no shared run the correlations are +0.11 to +0.20
  and +0.18 to +0.23 (checked here: `exploratory/check_r.py`).
- For reference, the 410m's own step-64,000 state predicts its end with skill 0.65.

# Is the checkpoint-specific part a PolyPythias property? (Addendum S)

Numbers from `pythia/phase8.py` (`results/pythia/outcomes_s.json`).

| Prediction | Outcome | Numbers |
| --- | --- | --- |
| S1 seed 1 vs seed 2 at least 1.3 times original vs seed 1 | pass | 0.208 vs 0.139 (original vs seed 2: 0.130) |
| S2 14m seed 2 worse at the end than at step 32,000 | pass | 3.642 vs 3.626 nats (3.716 at step 64,000) |

Also reported: variance of each run's own change between steps 142,000 and 143,000: original 0.079, seed 1 0.241,
seed 2 0.264.

# Review of Addenda P-R and the bottom line (29 Dec)

A further agent recomputed everything (`reviews/review_p_to_r.md`, scripts in `reviews/scripts/p_to_r/`; it was stopped before finishing
two extra toy checks, so its sections 1.6 and 2.6 are empty). All frozen numbers reproduce. Readings corrected:
- **Forecast (R).** The forecast's direction is right (correlation 0.23; the 70m-to-160m step from runs that share
  nothing with the baseline, +0.18 to +0.23); it fails on its size. Skill = 2·rho·a - a^2 with rho = 0.23 and a = 0.82
  gives -0.29; shrunk by a factor chosen on the other 410m run it reaches +0.05. "Learned first runs backwards, not
  forwards" is withdrawn.
- **Toy contest (P).** "All 72 runs" is 24 starting points, each tested on three related processes (same weights and
  random stream). In 14 of the 72 one-bit runs the flip left predictions untouched. Chance agreement from both
  splits is 0.56-0.74, and with 24 seeds the agreement is known to about ±0.2: "consistent with chance". The
  contest is decided by step 250 (median retention gap 0.9). "The start decides" holds for this one-dimensional
  contest at the default rate, not for toy training in general.
- **Learning-rate grid (Q).** The narrow model's 0.31 is two of six seeds ending in a different configuration. The
  absolute one-bit trace is about the same at both widths up to four times the default; the ratios differ through
  the denominators. A higher peak rate also means more learning-rate time and noisier steps, which these runs do
  not separate. Narrow-to-wide disagreement: about 20-65 times.
- **Bottom line.** "95-96% shared" is mostly token difficulty (a 160m and a 410m share 91%) and is dropped. The part
  two runs do not share includes the 410m reference's own noise (the small models' own run part is 12-30% of the
  baseline's error). The 84-91% depends on the anchor (160m: 0.51-0.84 with the 410m at steps 16,000 to 143,000).
  The reproducible departure from the path contains the effect of size but also the end-of-training learning-rate
  phase and interpolation between the 410m's checkpoints (for the 14m, the nearest 410m checkpoint instead of
  interpolation raises its systematic share from 0.084 to 0.139).

# Second course pairs (Addendum T)

Numbers from `pythia/phase7.py course2` (`results/pythia/outcomes_t.json`); ratios over original vs seed 2.

| Prediction | Outcome | Numbers (steps 2k, 8k, 32k; first pair in brackets) |
| --- | --- | --- |
| T1 second same-order pair within 0.1 of the first | pass | 0.57, 0.75, 0.82 (0.52, 0.71, 0.79) |
| T2 second other-order pair within 0.1 of the first | pass | 0.79, 0.91, 0.97 (0.76, 0.89, 0.94) |
| T3 same order below other order at each step | pass | all three steps |
