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
