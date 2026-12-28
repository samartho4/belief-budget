# Running decision log

Taste and design decisions that were not specified in the brief, logged as they came up.
Format: what was open, what I chose, what else I considered, why.

## D1. Which question to ask (28 Dec, after the literature pass)
- Open: the brief leaves the concrete question and framework to me.
- Chose: "When a transformer cannot hold every belief, which one does it give up, and what is the
  *currency* of that choice: loss per dimension, loss per bit, belief variance, or ease of learning?"
- Considered:
  1. Shrink d_model on Mess3 and watch the fractal degrade. Already done publicly
     (llevadot11/belief-geometry-finite-capacity; KyleJWright/squeezing-belief-geometries).
  2. Test Shai et al.'s conjecture that rate-distortion predicts geometry *during training*.
  3. Grid-world agents with bounded memory (Tishby & Polani framing).
  4. Joint vs factored representation under pressure (Shai et al. 2026 already covers most of it).
- Why: Wright's repo already shows a narrow model drops one of two processes, "cheapest first", but
  with one pair in which every currency agrees. The open question is which currency is the real one.

## D2. How to use agents
- Open: the brief says "swarm" but not for what.
- Chose: do reading, design and main code in one head; use separate agents only where independence
  buys something (blind re-implementation from a written spec, adversarial review).
- Considered: a research swarm for the literature; splitting experiments across agents.
- Why: the reading shapes the question, so it has to sit in one context. Two CPU cores also mean
  parallel agents would only queue for compute.

## D3. Process class: products of n-state switching processes
- Open: brief asks for "a class of processes" that big transformers learn and small ones cannot.
- Chose: independent factors, each an n-state sticky hidden category with noisy emission
  (n=2 telegraph, n=3 Mess3-type). Four knobs per belief that can be set separately: value (nats),
  read-out dimensions (n-1), bits, and memory length. Tokens are the composite symbol.
- Considered: Mess3 / RRXOR from the paper; group walks (S3, A5); grid worlds; Bloch-walk factors.
- Why: to tell currencies apart, the currencies must be separately adjustable. Mess3 has one size
  and degenerate directions; group walks mix up representation and computation.

## D4. A "computational twin" to separate holding a belief from computing it
- Chose: hard version of any factor = running sum mod n of the same symbols. Same value, same bits,
  same read-out dimensions, but evidence appears only after comparing neighbouring tokens.
- Considered: parity since last reset (even process); non-abelian group products; double sums.
- Why: it changes exactly one thing.

## D5. What "narrow" means: only the residual stream shrinks
- Chose: heads (4), head size (4) and MLP (64) stay fixed while d_model goes 1..8. No LayerNorm.
  Relative position bias, so positions do not use up residual dimensions.
- Considered: scaling heads and MLP with d (GPT-style); keeping LayerNorm and absolute positions.
- Why: at d = 1..8, LayerNorm removes about two dimensions and positions use more, so "width 3" would
  not mean three usable numbers. The standard version is run as a robustness check instead.

## D6. Own trainer in C instead of PyTorch/JAX
- Considered: JAX with vmap (measured 6 ms/step per model), PyTorch.
- Why: two CPU cores, no GPU. With 1-8 numbers per position the frameworks are mostly overhead; the C
  version runs at 1-2 ms/step, which buys seeds. Gradients are tested against JAX autodiff.

## D7. Main outcome: per-belief retention from exact KL, not probe R^2
- Chose: retention_k = 1 - KL(true || model marginal for factor k) / KL(true || uniform).
- Considered: linear-probe R^2 (field standard); total loss only.
- Why: it says what the model *uses*, has a natural 0 and 1, and probes are then a second,
  independent reading instead of the headline.

## D8. Theory computed as an optimum, not as a formula
- Chose: numerically exact optimum for each kind of scarcity (d numbers + softmax; bits via the
  information bottleneck; one filter per direction), all from the process alone.
- Considered: Gaussian approximations (PCA / water-filling), which are closed-form but wrong for
  strongly predictive or many-way beliefs.

## D9. Pilot runs first, then freeze
- Pilots (28 Dec, before the freeze) used one 4-factor process, a few pairs, and the slow/hard
  pair. They suggested the hypotheses; the frozen runs use new processes, new seeds, stated criteria.
- Considered: calling everything exploratory; or pre-registering without pilots.

## D10. Ways the first sharing results changed the plan (28 Dec, 03:55)
- Saw: with one dimension, two equally valuable beliefs are stored as their sum OR their difference.
  The two are equivalent by symmetry, so a probe for "the" predicted mixture fails on half the seeds.
- Chose: score the better of the equivalent mixtures, and say so. Considered: aligning signs per model by
  hand; dropping the probe result.
- Saw: a minority of seeds share even when memories differ a lot. All-layer probes recover both beliefs
  there, i.e. the model uses the two layers as two storage slots.
- Chose: add a follow-up with 1, 2 and 3 layers (not pre-registered, reported as exploratory).

## D11. How to make bits scarce
- Open: rate-distortion needs a bit limit, and a narrow noiseless stream does not have one.
- Chose: a wide stream (16) with Gaussian noise at fixed power after the last block, then an MLP decoder.
- Considered: vector quantisation / a discrete code; low-precision weights; an explicit information
  penalty (would build the theory into the loss); noise in every layer (attention could average it out).
- Why: differentiable, has a known capacity, and sits after the last attention layer, so no route
  around it. The decoder is there because rate-distortion assumes an arbitrary one.

## D12. At what budget to compare rate-distortion with a narrow model
- Chose: at the same total retained information, and compare only how it is split between beliefs.
- Considered: estimating bits in the narrow stream (ill-defined without noise); fitting a trade-off parameter.
- Why: it gives the theory its best chance and leaves no free parameter.

## D13. Train on sampled tokens, score on exact probabilities
- Considered: training on the exact posterior (same expected gradient, much less noise).
- Why: sampled tokens are what language models see; exact scoring removes evaluation noise anyway.

## D14. Third theory added when the first ideal fell short
- Saw in pilots: the ideal d-number code often *shares* one dimension between two beliefs; transformers
  mostly do not.
- Chose: treat that as the main mechanistic question (one filter per direction) and test it by widening
  the stream while keeping the output just as narrow.
- Considered: reporting it as optimisation error; longer training only (tried: 40k steps changes nothing).

## D15. Extra idealised control for the noisy channel
- Saw: at very low signal-to-noise, transformers favour the 2-way belief, which rate-distortion does not.
- Chose: also compute the best one-position code for the same channel with beliefs given for free.
- Considered: only reporting the mismatch.
- Why: it separates "transformer is sub-optimal" from "rate-distortion assumes long block codes".

## D16. Grouping test (Addendum A)
- Chose: four equal beliefs, two dimensions, ask who shares with whom.
- Considered: larger random sets; a formal proof of the one-filter rule for one layer.
- Why: it is the most direct way for the rule to be wrong in a setting I had not looked at.

## D17. What to do when the ideal theory missed (28 Dec, 04:50)
- Saw: some transformers beat the computed "best d-number code" by up to 0.013 on equal-value pairs.
  Cause: sum and difference codes are equally good in law but not on a finite sample, and my solver
  polished only one of them; also the solver restricts codes to linear functions of the log-odds.
- Chose: leave the frozen predictions alone for scoring, recompute the one-filter limit on the
  exact scoring contexts with both kinds of start, and report the gap to the strict bound separately.
- Considered: silently replacing the predictions; a much larger evaluation set.

## D18. Trimmed the robustness grid (28 Dec, 04:10)
- 330 -> 196 runs (one seed for most variants, first four processes with at most 7 dimensions) because the
  replication agent was sharing the two cores. Considered: dropping variants instead; dropping widths.

## D19. What to do with a hostile review that was mostly right (28 Dec, 06:15)
- The reviewer found an arm I had under-reported (narrow stream + MLP decoder reverses the order from width 3), a
  pre-registered rival that beats rate-distortion under noise (equal shares), counts that were not
  independent, and an alternative to my explanation of sharing (first come, first served).
- Chose: change the text, and spend compute on the alternative before the remaining robustness runs.
- Considered: answering in prose only; finishing the robustness grid first (it was already queued).
- Cost: robustness grid cut again, 196 -> 91 runs (variants on two processes, GPT-2-style on four).

## D20. A frozen criterion I now think was badly set
- H1 demanded that *every* rival be 1.5x worse. "Learned first" is only 1.2x worse, because for easy beliefs it
  makes nearly the same prediction (rank correlation 0.92 with value per dimension).
- Chose: report H1 as failed, and use the contest experiment to separate the two.
- Considered: redefining the rival set after the fact; scoring only cases where the two disagree
  (done as an extra: 108 cases, value per dimension closer in 60, learned first in 48).

## D21. How to separate "filter mismatch" from "first come" (28 Dec, 06:28)
- Chose: start from a model that already shares, then change the beliefs' memories underneath it.
- Considered: matching learning speeds by tuning values (changes the ideal code too); freezing attention
  kernels by hand; more seeds of the original experiment (cannot separate them).

## D22. Where the headline ended up (28 Dec, 07:05)
- The frozen hypothesis said "value per dimension". The data said "learned first by a wide model", which is
  just as good on easy processes and three times better on processes with hard beliefs.
- Chose: rewrite the report around the rule that survived, and say that it was the rival.
- Considered: keeping the original headline with hard beliefs as an exception.

## D23. Question 2: which process to propose
- Chose: random-access memory (write bits, then ask for one of them).
- Considered: a mixture of many biased coins (the belief is a softmax of a two-number count, so it is
  present but not linearly); hidden parity with almost no effect on the next token; a pseudorandom
  generator whose state cannot be inferred.
- Why: it uses something specific to transformers (looking back is free), and it can be tested.
- Tested it although the brief said evidence was not needed, because a wrong answer would be cheap to catch.

## D24. Form of the hand-over
- Chose: an editable report with five figures, a code archive with its commit history, and this log.
- Considered: a LaTeX paper; a notebook; a dashboard of runs.

# Second phase: Pythia (28 Dec, from 12:31)

## D25. How to test the rule outside toy processes
- Chose: the Pythia suite, because every size sees the same data in the same order and keeps 154
  checkpoints, so "learned first" can be read off a larger model directly.
- Considered: OPT checkpoints (Xia et al. 2023 already did the matched-perplexity comparison there, and
  there are few small sizes); training my own suite here on public-domain text (on two CPU cores it would
  be too small to count as a language model); sparse-autoencoder features (needs labelled features first).
- Needs Hugging Face, which this workspace blocks; asked the user to allow it rather than look for mirrors.

## D26. Unit of analysis
- Chose: the loss on each token of held-out text, scored against the reference's per-token losses.
- Considered: clustering tokens into "quanta" first (Michaud et al.); benchmark tasks such as BLiMP; ratios
  per token (unstable when the gain is near zero, so ratios are only used over bins).

## D27. What "learned first" means for a language model
- Chose: the reference at the step where its mean loss equals the small model's (one parameter, the same
  form as every rival), plus a per-token learning time (half of the final gain) for the binned tests.
- Considered: an all-or-nothing cut-off on learning time (the toy's form; too sharp for tokens, which are
  learned gradually); matching on training compute instead of loss (would favour no rule).

## D28. Which rivals, and how to make them comparable
- Chose: six rivals translated from the toy study (equal shares, rate–distortion as water-filling over
  tokens, largest gains first, the best k-number code), plus two that only make sense here: hedging
  (temperature) and frequent first (the quantization model's ordering, with bigram counts as a proxy).
  Every rule is matched to the small model's mean loss, so only the *split* of the loss is compared.
- Considered: letting each rule pick its parameter for least error (kept as a robustness check); a free
  additive constant per rule (makes the null too strong to beat).
- Hedging was added because a less-trained model and a smaller model are both less confident; without it,
  learned first could win for that reason alone.

## D29. Which models
- Chose: 14m, 31m, 70m (six layers each, widths 128/256/512: a pure width series, like the toy) and 160m;
  reference 410m, the largest model whose 30-odd checkpoints can be scored on two CPU cores in about an hour.
- Considered: 1b or 1.4b as reference (several times slower; kept as an optional check); the deduplicated runs
  as main models (used only as independent runs if seeds are missing).

## D30. Blind predictions instead of a pilot
- Chose: freeze predictions and pass marks before downloading anything; record purely technical checks in a
  later addendum if needed.
- Considered: a pilot on validation text first, as in the first phase. Seeing rule scores on any Pythia data
  would have informed the pass marks, and the user can judge blind predictions more easily.

## D31. Numerical precision
- Chose: bfloat16 matrix multiplies inside the network (the CPU has bfloat16 matrix units, about 8× faster)
  with the read-out and log-softmax in float32; to be checked against float32 on real checkpoints.
- Considered: float32 throughout (about 5 hours for the reference trajectory); bfloat16 everywhere
  (read-out rounding errors would add noise to every token).

## D32. Which text
- Chose: the Pile test split, packed with document separators as in training, from the uncopyrighted copy
  (the original is no longer distributed).
- Considered: only long documents (biases the domain mix); text written after 2020 (a different distribution
  from training).

## D33. Numerical precision, after the check failed (28 Dec, 13:40)
- The bfloat16 check I fixed in advance failed badly (0.11-0.35 nats per token), so float32 became the rule.
  Float32 makes each 410m checkpoint take about 6 minutes, which would stretch the run to about 6 hours.
- Chose: find where the error comes from (attention in bfloat16) and allow bfloat16 only in the linear layers,
  only for the expensive 410m runs, each checked against float32 with the same limit.
- Considered: float16 (no faster than float32 on this CPU); fewer reference checkpoints or fewer sequences
  (changes frozen choices); bfloat16 everywhere with a looser limit (moving the goalposts after a failed check).

## D34. Getting 40 GB of checkpoints through a rate-limited network (28 Dec, 13:20-14:30)
- The Hub's API (file listings, Xet tokens) answered 429 from this network within minutes, and file lookups
  began to as well. Chose: plain file requests only, the original float16 release files (45% smaller than the
  later float32 conversions, and the only format the seed runs have), one config download per run, and the
  next checkpoint downloading while the current one is scored.
- Considered: asking for a Hugging Face token (a credential the user would have to hand over); mirrors that
  re-serve the Hub (a way round the network policy); fewer checkpoints (changes frozen choices).
- Checked: both file formats give the same weights (14m bit-identical; 14m-160m final losses equal to four
  decimals), and the two seed runs really differ (410m: 0.36 nats mean per-token difference, correlation 0.96).

## D35. Two failed Pythia predictions (28 Dec, 16:40)
- F4 (closed-form best code at the small model's width beats it by 0.2 nats) and F6 (14m keeps under 30% of the
  latest-learned third) failed. Chose: report both as failed, explain why (the closed form is a second-order
  approximation; 81% of tokens are learned before any matched step, so the latest third is mostly early tokens),
  and turn the open question into a next experiment.
- Considered: re-binning F6 by learning step, where the drop is steep (the curve is shown, but F6 stays failed);
  training the bottleneck now (about an hour of compute here, and it would not change the frozen outcome).

## D36. Analysis while the exploratory part was still scoring (28 Dec, 16:32)
- Chose: run the final analysis as soon as the independent runs were scored, and write the report while the
  small models' own trajectories were still being scored. The resampling seeds are fixed, so the pipeline's own
  final run reproduces every number and only adds the trajectories.
- Considered: waiting for the whole pipeline (another hour of the user waiting).

## D37. Where the result goes and how strongly to state it
- Chose: a new report section after the toy results, a bold line in the summary ("carries over, but softened"),
  the two failures in Checks, and the next experiments rewritten around what is still open.
- Considered: leading the report with Pythia (the toy results are the mechanism and most of the evidence);
  a separate document (splits one argument in two).
- Two extra checks were added after seeing the main result and are labelled as such: other small models as
  predictors, and a frequency control for the order test.

## D38. Responding to the second adversarial review (28 Dec, 17:00)
- The reviewer found three overclaims in the first draft of the Pythia section: the second training run called
  a ceiling, small models keeping late tokens "beyond" the rule, and the 410m model as the best guide.
- Chose: verify each number myself, add the checks to the analysis code, redraw Figure 7 with the learned-first
  prediction dashed beside each model, and rewrite the summary, the section and Checks. The frozen outcomes
  (F1-F6) stay as they were scored.
- Considered: keeping the draft and adding caveats at the end (the headline would still overclaim); dropping the
  ceiling comparison (it is informative once called what it is).

## D39. How to put intervals on the Pythia scores
- Frozen: resample the 96 sequences (refitting every rule's parameter each time).
- Added: resample the 76 documents instead, because long documents span many sequences and their tokens are
  not independent. Intervals widen (up to 2.6 times for the weakest rules) but no comparison changes.
- Considered: per-token resampling (far too narrow); resampling domains (only 10, too few).

# Third phase: what small language models give up (28 Dec, from 18:06)

## D40. Which question to take next
- Chose: what the small models give up, and where they depart from learned first, using the losses already
  scored plus one short-context pass.
- Considered: training the best narrow read-out (settles F4, about an hour of compute, a narrower question);
  sparse-autoencoder features (needs features first); new benchmarks of facts (new data, new scoring).

## D41. How to sort tokens into kinds
- Chose: seven kinds from the token's own text and its neighbour (copy, number, word piece, name, function word,
  other word, symbol), grouped into knowledge (names, numbers) and skills (copying, word pieces, function words).
- Considered: a part-of-speech tagger or entity recogniser (heavier, and its errors are harder to see); clustering
  tokens by their loss curves (would be circular); fact benchmarks such as LAMA (a different text distribution).
- Names and numbers stand in for knowledge only roughly; copying is taken out first, so a name repeated from
  earlier in the text counts as copying.

## D42. Comparing kinds fairly
- Chose: regress each small model's residual from learned first on kind, with fixed effects for gain decile,
  learning time, domain and target frequency, so a kind is compared with others of the same size of gain, the
  same learning time and the same frequency. Added the frequency control before freezing, after a dry run made
  clear that "knowledge" would otherwise partly mean "rare".
- Considered: raw retention by kind (confounded by when each kind is learned); a model of the residual per kind
  without controls.

## D43. Measuring long-range context
- Chose: score the 410m model (and the 14m) with context cut to 64-127 tokens, using overlapping windows so that
  every token is scored once; long-range = not copying and more than 0.5 nats worse.
- Considered: position in the sequence (confounded with document structure); attention patterns (indirect); a
  much shorter window (mixes long range with ordinary syntax).

## D44. Reading the third phase (28 Dec, 19:00)
- Two of five predictions held (long-range context; names, numbers and long-range tokens are learned late), three
  failed (knowledge is not lost beyond learned first; late training neither adds less knowledge nor favours
  frequent tokens in 70m and 160m). Chose: say plainly that the knowledge idea failed, and that learned first
  already accounts for the knowledge small models lack.
- Added after seeing the results, and labelled so: the long-range result with learned first from the independent
  410m run (it holds for 31m-160m, not for 14m), and the frequency tilt in 14m and 31m.
- Considered: reporting the 14m long-range result without the independent check (it passed as frozen, but the
  check shows it may be a selection effect).

## D45. Responding to the third-phase review (28 Dec, 19:15)
- The reviewer found that one machine-generated JSON page (11% of the text) drives the numbers result and half
  of the long-range result for 31m and 70m, that "exactly as much" overstated a null result, that the copying
  comparison was not like for like, and that the comparison with the toy processes was unsupported.
- Chose: verify each point, report the frozen outcomes unchanged, state the long-range result at its size
  without that page and with the independent reference, replace the copying comparison with one over all
  tokens, and drop the toy comparison and the drift results from the text.
- Considered: re-running the frozen analysis without the page as the main result (that would be choosing the
  analysis after seeing the data); dropping the page from the test set altogether (same problem).
- Lesson for later tests: pick test text by documents of similar length, or cap each document's share.

## D46. Splitting departures into systematic part and run noise (Addendum I)
- Chose: compare each small run with its own, independent 410m path (original with original, seed 1 with
  seed 1), so the path's own checkpoint noise is independent between the two; the covariance of the two runs'
  residuals is then the systematic part.
- Considered: both runs against the same path (the path's noise would count as systematic); averaging the two
  runs first (mixes the parts).

## D47. Testing lock-in in real language models (Addendum J)
- Chose: persistence = correlation over tokens between the run-to-run difference at step t and at the end,
  means removed; also reported with each run's position on the 410m path removed, and with the part that is
  linear in token difficulty removed (one run being more confident overall).
- Considered: each run's own autocorrelation over time (dominated by learning that both runs share); comparing
  absolute losses (dominated by the path).
- Pass marks (0.3 at step 4,000; at least half the step-64,000 value): set to separate early lock-in from late
  formation.

## D48. Reading the lock-in test (28 Dec, 20:05)
- All three predictions failed. Persistence at step 4,000 is 0.04-0.06 for every size; the run-to-run
  difference forms steadily through training while its size stays roughly constant.
- Chose: report it as a clean failure of the toy study's lock-in in real language models, then ask whether the
  start matters at all (K) and what shape the turnover has (L, M), each frozen before scoring.
- Considered: stopping at the failure (leaves the obvious next question open).

## D49. The late-training slump of the 70m and 160m (exploratory, original runs only)
- Chose: score the same checkpoints with short context (64-127 tokens) to split the rise into use of distant
  text and the rest; one download now serves both scorings.
- Considered: position in the window (done: nearly flat, not decisive); frequency bands (done: rare tokens rise
  most); last-layer anisotropy as in Godey et al. (2024) (not needed for the first question).

## D50. Which 160m runs share a start (Addendum K)
- Chose: check the PolyPythias decoupled runs by hashing the first 4 KB of the first six weight blocks, read with
  HTTP range requests, at steps 0, 1 and 2. Weight-seed 1 counts as a same-start run: it was reset to the
  original's weights before its first update (also reported in arXiv 2610.30884).
- Considered: trusting the model cards (wrong for the weight-seed runs); downloading whole step-0 files (650 MB
  for one comparison); leaving the weight-seed runs out.

## D51. Pass marks for the start test
- K1: lasting share below 0.10 with the interval's upper end below 0.20. Persistence from step 4,000 is about
  0.05, so a large lasting mark of the start would have to appear only later; the interval rule stops a noisy
  estimate from passing. K2: ratio at least 0.8 at step 2,000. K3: within 0.15 at step 32,000.
- Considered: one pair only (original vs data-seed 1), which would be exposed to the original's late slump.

## D52. One turnover clock for all sizes (Addenda L and M)
- Chose: fit persistence = A·exp(−k·x) on every value already seen, with x = learning-rate-weighted steps still
  to come, and predict each unseen value within 0.10 (160m, the late 70m points, the same-start pair). Then test
  the curve's level-off below 1 with dense late checkpoints of the cheap 14m and 31m runs.
- Considered: plain steps as the clock (fits a little worse; the two differ too little on the new points to be
  told apart); two exponentials (too many parameters for the points).

## D53. Download economy
- Hugging Face now warns that anonymous downloads from this machine are near a quota, after which they are
  throttled or blocked. Chose: score full and short context from one download, check weights with range
  requests, prefer the 14m and 31m where they answer the question, and not work around the quota.

## D54. The weight-seed 1 run (after seeing Addendum K's results)
- It ends far worse than the other 160m runs because of a late slump (in line at step 100,000, 0.10 nats worse at
  the end), and it is over-represented among same-start pairs, so the frozen estimate came out negative.
- Chose: report the frozen K1 as it came out, label it as passing for a poor reason, and add the comparison with
  that run left out (written into `phase6.py`, marked as added afterwards), scoring one extra checkpoint of it
  (step 100,000) to see when it went wrong.
- Considered: weighting pairs so each run counts equally (still lets one bad run move everything); replacing it
  with weight-seed 2 (a fresh choice made after seeing the data); dropping it silently.

## D55. Reading the start and clock tests (28 Dec, 21:15)
- K2 failed narrowly: a shared start is still visible at step 2,000 (0.76, not 0.8) and fades by about step
  8,000. L1 failed on one of seven values, at the 160m's late slump. Everything else held: no lasting mark of the
  start, one clock for all sizes and for same-start runs, a fast part made in the last 1,000 steps.
- Chose: report the pattern as "runs forget where they started within a few thousand steps, and their quirks are
  rewritten on a learning-rate clock", with the two misses stated where they occur.
- Considered: re-fitting the clock without the slumping 160m points (would hide the one miss).

## D56. Treating the weight-seed runs as same-start, same-data-order runs (Addendum N)
- Seen first: weight-seed 1 changes on the same tokens as the original far more than any other pair (0.51 late,
  0.16 mid-training, against 0.01-0.19), while disagreeing with it only a little less than unrelated runs.
- Chose: test the model cards' statement that these runs keep the original's data order on a fresh run
  (weight-seed 2), with predictions frozen before scoring it, rather than assume it; and ask how much disagreement
  survives sharing both start and data order.
- Considered: trusting the cards (Tang et al. 2026 report that the first update already differs, so I would not);
  reconstructing the data order from the Pile index (several GB of downloads against a nearly used quota).
- Pass marks: change correlation with the original at least 0.3 and 0.15 above that with seed 1 (late), 0.08
  above (mid-training), from the gap seen for weight-seed 1; disagreement at least 0.75 of an unrelated pair's,
  below the 0.89 seen for weight-seed 1, to leave room for chance.

## D57. How fast same-start, same-order runs drift apart (Addendum O)
- Chose: score weight-seed 2 at five early steps and set its drift beside the same-start, other-order pair.
- Considered: weight-seed 1 (it slumps at the end, which does not matter early, but weight-seed 2 is the cleaner
  run); only late steps (would not show how fast).

## D58. Answering the review of Addenda I-O (29 Dec, 03:13)
- Chose: keep every frozen outcome as computed, and add beside it: losses capped at 20 nats for variance-type
  numbers (0-2 tokens per run exceed it), document 37 left out, the weight-seed runs counted as sharing the
  original's data order, and a leave-one-run-out range, since runs, not documents, are the main uncertainty.
  Freeze the 29 values behind Addendum L's curve in `clock_fit.py` so it reproduces. Drop the claims the review
  showed wrong: a learning-rate clock, "renewed every 1,000 steps", the 70m's late growth, "3-4 times on content".
- Considered: re-freezing the predictions on capped losses (would rewrite history); a trimmed estimator instead of
  a cap (similar numbers, harder to explain); a pair model with one effect per run (reported, but with 4 degrees
  of freedom too fragile to lead with).

## D59. What to call the main finding of this round
- Chose: "two runs of one model disagree about individual tokens almost as much when they share their start and
  their data order as when they share nothing; the shared recipe is visible early and fades." It survives the
  review (capped, document 37 out, leave-one-run-out ranges 0.92-1.01 at the end), it was tested with frozen
  predictions (N3, O1, O3), and it matches a known result for image classifiers (Summers and Dinneen 2021).
- Considered: "quirks turn over on a learning-rate clock" (not supported); "a shared start is forgotten" (true
  only up to about 4-8%).

## D60. Testing the recipe's grip in the toy processes (Addendum P)
- Chose: the E5 contest with a one-dimensional stream, where a run must keep one of two beliefs, at the value
  ratios where seeds disagree; per seed, four variants that each change one thing (one bit of one starting
  weight, the data stream, the starting weights), plus replays to show training is deterministic.
- Considered: wider models (the choice is no longer discrete); comparing seeds only (cannot separate start from
  data); perturbing part-way through training as in arXiv 2611.28830 (left for later: the first question is
  whether the start or the data decides at all).

## D61. Reading the toy test (29 Dec, 03:37)
- All four predictions passed cleanly: in the toy contest the starting weights alone decide which belief is kept,
  within the first 250 steps; one bit and the data stream change nothing.
- Chose: report it as the opposite of Pythia (where neither start nor data decides a run's quirks), with the
  difference put down, tentatively, to one discrete choice against many small continuous ones.
- Considered: calling the toy chaotic near the tipping ratio (it is not: agreement 1.0 at every ratio tested);
  explaining the winner from the starting embedding (tried; it does not work).

## D62. Looking for the switch between a stable toy and an unstable language model (Addendum Q)
- Chose: one toy process with four beliefs, a narrow and a sufficient width, and five peak learning rates up to
  8 times the default, measuring the one-bit twin's disagreement per token exactly as for Pythia.
- Considered: model size (the toy cannot get near Pythia's), data richness (no clean knob), perturbing part-way
  through training (a second step once the first shows whether the rate matters); widths 3 and 13 (13 took ten
  times as long as 3; 8 is enough to hold all seven read-out dimensions).

## D63. Reading the learning-rate grid (29 Dec, 03:54)
- Q1 and Q3 passed; Q2 met its mark exactly (0.90) though the frozen code, by rounding, printed a fail. Reported
  with that note rather than silently recoded.
- Chose: the reading "the toy turns sensitive as the learning rate rises (one bit: from 0.04 to 0.38 of unrelated
  runs' disagreement at d = 8), but even at 8 times the default it stays well short of Pythia's 0.9-0.96 for runs
  that share start and data"; language models sit further into the sensitive regime, for reasons the toy cannot
  settle (longer training, continual numerical noise, size).
- Considered: claiming the learning rate as the explanation of Pythia's instability (the toy shows only that the
  rate is one switch).

## D64. Forecasting from small models (Addendum R)
- Chose: the simplest forecast that follows from "being small is being early" (each token's loss as a straight line
  in mean loss over the best small-model states, read at a mean loss a scaling law would give), against the
  nearest small model; the other 410m run as the ceiling.
- Considered: fitting curves per token (too few states near the frontier); using the 410m's own early checkpoints
  (not a forecast from small models); classification of big gains only (reported as a secondary number).
- Reading (29 Dec, 03:58): all three predictions failed. Learned first runs backwards, not forwards: a small model
  is a larger one's past, but its own trends do not show what the larger model learns next.

## D65. Answering the review of Addenda P-R (29 Dec, 04:37)
- Chose: keep the frozen outcomes; withdraw the exploratory "-0.07, the wrong way" (a shared-checkpoint artefact,
  confirmed here); rewrite the report's forecasting, toy and bottom-line paragraphs with the review's scope limits;
  drop "95-96% shared"; give the bottom line with its anchor dependence.
- Considered: restarting the review to finish its two extra toy checks (the review was stopped; not restarted
  without being asked); re-freezing the forecast with shrinkage (would be a new prediction on seen data).

## D66. Putting the history under the user's name (29 Dec, 05:08)
- Open: 77 commits were made as "belief-budget <research@local>", which GitHub links to nobody.
- Chose: rewrite author and committer of every commit to Samarth Sharma with the account's GitHub no-reply address
  (142962370+samartho4@users.noreply.github.com), keeping author dates, commit dates, messages and file contents.
  Checked commit by commit: dates and messages identical, trees identical apart from the one file in D67. After the
  push GitHub links all commits to samartho4.
- Considered: the account's own email (would be published in every commit, and GitHub can refuse such pushes when
  email privacy is on); keeping the old identity with Co-authored-by trailers (no contribution-graph credit);
  squashing to one commit (would erase the record that each prediction was committed before its data).

## D67. What goes on main (29 Dec, 05:08)
- Chose: take `results/pythia/text.npz` (token ids of 172k tokens of Pile text) out of main's history. `python
  pythia/data.py` rebuilds it; a rebuild from the cached download was identical, and data.py now checks the result
  against SHA-256 sums in `results/pythia/text_sha256.json`. Per-token losses and other intermediate data stay off
  main (D72).
- Considered: keeping it (easiest reproduction, but redistributes third-party text if the repository is made public,
  and a published file cannot be recalled); git LFS (one more tool for every reader).

## D68. Visibility, name and branch (29 Dec, 05:15)
- Chose: a private repository, samartho4/belief-budget, default branch main. Making it public later is one setting;
  the reverse cannot recall copies. Created through the web page, since this session's GitHub access cannot create
  repositories.
- Considered: public at once (the first request asked for community engagement; the next message allowed private).

## D69. Credit, voice and licence (29 Dec, 05:17)
- Chose: Samarth Sharma, the name on the GitHub profile, as author of the commits, the licence and the citation
  file; a short note in README and REPORT that Claude produced the experiments, code and text as a research agent on
  Samarth's brief, and that the report's "I" is the agent's. MIT for code, CC BY 4.0 for text and figures.
- Considered: no note (the report's first person would then read as Samarth's); Claude as an author in
  CITATION.cff (citation practice does not list AI systems as authors); Apache-2.0 (heavier, patent clause); no
  licence (nobody could reuse anything).

## D70. What a newcomer gets on main (29 Dec, 05:17)
- Chose: README with the findings first and the full report as REPORT.md (exported from the Claude doc, figures
  taken from `figures/`); downloads default to `~/.cache/belief-budget`; the analyses no longer import PyTorch;
  C-trainer tests skip on CPUs without AVX-512; pinned versions in requirements.txt; reviews and exploratory scripts
  in their own folders; the early toy-phase draft removed.
- Considered: CI on GitHub Actions and issue templates (started, dropped at the user's request); a portable C
  trainer without AVX-512 (left as an open task).

## D71. A branch to carry the work into a new session (29 Dec, 05:17)
- Chose: branch `agent-workspace` with HANDOVER.md (state, standing instructions, next steps), and the data needed to
  rerun every analysis without downloads: per-token losses, grids, counts, the evaluation text, the toy per-token
  losses (about 130 MB). CLAUDE.md on main points a new agent session at it. Left out: the 410m feature caches
  (517 MB, single files over GitHub's 100 MB limit; bestcode.py rebuilds them) and the raw Pile prefix (92 MB;
  data.py downloads it).
- Considered: everything on main (heavy for readers); a second private repository (the user asked for a branch);
  git LFS.
