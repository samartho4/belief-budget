# Predictions and criteria, frozen before the main runs

Frozen 28 Dec 2026. Commit order in this repository shows what was fixed before what.

**Question.** When a transformer cannot hold every belief about its data-generating process, which
belief does it give up, and which theory predicts the choice?

**Data.** Products of independent n-state switching processes (`beliefbudget/process.py`,
`experiments/spec.py`). For each belief k the exact Bayesian prediction p_k is known.
**Outcome.** retention_k = 1 − KL(p_k ‖ model's marginal for k) / KL(p_k ‖ uniform), averaged over
512 held-out sequences × 32 positions. 1 = held exactly, 0 = absent.

## What I had already seen (pilot, not used in any result)
One 4-belief process at widths 1–7 and 16, three equal-value pairs plus three unequal pairs at width
1 (some with a wide stream and rank-1 read-out), one 2-way/8-way pair with few dimensions or few
bits, one plain/hard pair at four value ratios (4 seeds). They suggested H1–H5 below. The main runs
use other processes or parameters, new training seeds, and more of both.

## Theories compared (all computed from the process alone, `results/predictions.json`)
- **Best d-number code**: the loss-optimal predictor whose logits are linear in d numbers.
- **Whole dimensions**: same currency, but each belief gets an integer number of dimensions.
- **Rate–distortion**: optimal split of a *bit* budget between beliefs (information bottleneck),
  at the same total retained information as the model being scored.
- **Belief variance**: top-d principal components of the belief vector, with the best read-out.
- **Most valuable first**: beliefs in order of total value, not value per dimension.
- **Learned first**: beliefs in the order in which a wide model reaches 50% retention.
- **Equal shares**: every belief keeps the same fraction.
Error of a theory = mean absolute difference between predicted and observed retention over beliefs,
averaged over processes, widths and seeds.

## Hypotheses and what would count against them
- **H0 (sufficiency).** Wide models (d = D + 6) retain ≥ 97% on average in every plain process.
- **H1 (currency).** On 24 random plain processes at widths 1…min(D−1, 6), the best d-number code
  has error ≤ 0.10 and every rival outside its family (rate–distortion, belief variance, most
  valuable first, learned first, equal shares) has an error at least 1.5× larger.
  *Fails if any of them comes within 1.5×.*
- **H2 (loss).** Total retained information is within 0.05 of the best d-number code on average and
  never exceeds it by more than 0.005.
- **H3 (dimensions vs bits).** On the 2-way/12-way pair (chosen from theory because the two currencies
  disagree): with one noiseless dimension the 2-way belief is kept (> 0.9) and the 12-way one is not
  (< 0.1). With a noisy 16-dimensional channel instead, rate–distortion has error ≤ 0.12 and beats
  the dimension theory; with few dimensions it is the other way round.
- **H4 (sharing needs equal memory).** Two equally valuable beliefs, one dimension. Sharing index
  = smaller / larger retention. Stream of width 1: index > 0.8 when memories match, < 0.25 when they
  differ 8-fold or more. Same pairs, stream of width 8 but rank-1 read-out: index > 0.7 throughout.
  *A read-out-only account predicts no dependence on memory in either arm.*
- **H5 (hard beliefs are locked out).** One dimension, slow belief vs fast belief. Both plain: the more
  valuable one is kept in ≥ 90% of seeds at ratios ≤ 0.7 and ≥ 1.5. Slow one hard: still lost in more
  than half of the seeds when it is worth twice as much. With a 2000-step head start it is kept in
  ≥ 90% of seeds at ratio 2, so the narrow model *can* hold it.
- **H6 (boundary of H1).** On 16 random processes that mix plain and hard beliefs, the error of the best
  d-number code is at least twice its error in H1.
- **H7 (what to probe for).** In width-1 models that share, a linear probe for the predicted mixture
  reaches R² > 0.9 while probes for either true belief stay below 0.7.
- **H8 (Q2 in the brief).** On the random-access-memory process a small transformer answers ≥ 99% of
  queries correctly and is within 0.5% of the optimal loss, while linear probes on all layers
  concatenated, at the last write position, get mean R² < 0.1 for register bits older than the last
  two tokens.

## Addendum A — 28 Dec, 04:03, after seeing H4's runs, before running these
- **H4b (who shares with whom).** Four equally valuable binary beliefs, two with long memory and two with
  short, in a width-2 stream. The read-out alone does not care which beliefs pair up, so if pairing
  were indifferent the two long-memory beliefs would share a direction in 1/3 of the seeds. Prediction: they
  do in ≥ 80% of the seeds in which all four beliefs are at least partly kept (retention > 0.1). Control: four
  beliefs with equal memory should pair up at random (no pairing above 60%).
- **Layers (exploratory, no criterion).** If the minority of seeds that share despite different memories
  does so by using the two layers as two filters, 1-layer models should show no such minority.

## Addendum B — 28 Dec, 05:44, after the first register run (n = 16), before running this
- H8 failed on the first seed: prediction is near-optimal (99.99% of queries) but older bits are readable with
  mean R² 0.18, not < 0.1, and one old bit with 0.98. The *untrained* network gives 0.72, so training removes
  most of it. Reading: a few heads leave a few mixtures of old bits behind, whatever the register length.
- **Prediction:** with a register of 48 bits, the mean R² for older bits falls below 0.1 while ≥ 98% of
  queries are still answered correctly.

## Addendum C — 28 Dec, 06:19, after an adversarial review of the draft, before running these
The reviewer (a separate agent) pointed out that "the belief learned first locks the stream" could explain why
unequal pairs do not share, that a head start could teach *any* model to ignore a symbol, and that the evidence for
"each layer adds a filter" rests on 3-4 of 8 seeds.
- **C1 (filter or first come?).** Train one belief alone for 2,000 steps, then both. If first-come lock-in explains
  the dropping, equal-memory pairs will also stay with the first belief. The filter account predicts that
  equal-memory pairs still end up sharing (index > 0.5) in ≥ 75% of 16 runs, and pairs with a 12-fold
  difference in ≤ 25%.
- **C2 (is lock-in about width?).** Same head start as in H5 for the fast belief, but in a stream of 8 numbers.
  Prediction: the hard belief is then learned (retention > 0.9) in all 12 runs. If not, the head-start result says
  nothing about capacity.
- **C3 (layers as filters).** 12 new seeds, 1-3 layers, memory ratios 3.4 and 6.8, with ordinary attention and with
  attention that depends on position only. If extra layers act as extra filters, deeper models beat the
  one-filter limit in both versions; if only content-dependent attention does it, they do so only in the first.

## Addendum D — 28 Dec, 06:28, after the first head-start runs of Addendum C, before running these
- **C1 has failed:** with a 2,000-step head start, equal-memory pairs do not share either (0 of the first 16 runs;
  I had predicted at least 75%). A belief that is learned first locks the stream whatever its memory. So the
  dependence on memory in H4 could be a side effect of one belief being learned earlier than the other.
- **D1 (start from sharing).** Train a width-1 model on the equal-memory pair until it shares (3,000 steps), then
  change the two memories and train 5,000 steps more. Nobody is "first" now. *First-come account:* sharing
  survives (weaker belief stays ≥ 0.4). *Filter account:* the weaker belief falls to the one-filter limit for the
  new pair or below (within 0.05), in ≥ 80% of the one-layer models that were sharing. Control: "changing" to
  the same equal-memory pair must leave sharing intact.
- **D2 (how long a head start locks).** Head starts of 25-800 steps on the equal-memory pair, compared with the gap
  between the two beliefs' natural learning times in wide models. If the natural gap for unequal pairs is
  shorter than the shortest head start that locks, first come cannot explain H4 on its own.

## Addendum E — 28 Dec, 07:21, after the robustness runs, before running these
- On four easy processes, GPT-2-style models (LayerNorm, learned absolute positions) do not separate the best
  d-number code (error 0.11) from rate-distortion (0.12). Two sharper checks in that architecture:
- **E1.** On the 2-way/12-way process the 2-way belief is still kept first: at the smallest width where anything is
  kept, its retention exceeds 0.8 while the 12-way belief stays below 0.2.
- **E2.** On four processes with hard beliefs, "learned first" (order taken from wide GPT-2-style models) has less than half
  the error of the best d-number code.

## Addendum F — 28 Dec, 12:52, Pythia; written before any Pythia checkpoint or Pile text was downloaded
Question: does a capacity-limited *language model* keep what a larger model learns first? The Pythia suite
trains every size on the same data in the same order and keeps checkpoints, so "learned first" can be read off
directly. Code: `pythia/`. No pilot: these predictions are made blind.

**Set-up (fixed now).**
- Text: the start of the Pile *test* file, documents joined by `<|endoftext|>` as in training, cut into 96
  sequences of 1,024 tokens (98,208 predicted tokens). Unigram and bigram counts: 30 M tokens from the Pile
  validation file (separate documents). Unigram loss of a token: −log((count + ½)/(total + ½·50,304)).
- Test models (final checkpoint, step 143,000): Pythia 14m, 31m, 70m (all 6 layers; widths 128, 256, 512) and
  160m (12 layers, width 768). Reference: Pythia 410m (24 layers, width 1,024), 24 checkpoints from step 64
  to 143,000, plus extra checkpoints until each test model's matched point lies between checkpoints at most
  1,000 steps apart. Independent runs (second seed if one exists, otherwise the deduplicated-data run) give a
  noise ceiling for each test model and a second reference trajectory.
- Gain of a token = unigram loss − reference's final loss. Each rule predicts the test model's per-token loss
  from the reference and has one parameter, set so that its mean equals the test model's mean loss:
  1. **learned first:** the reference at the training step where its mean loss equals the test model's
     (interpolated between the two neighbouring checkpoints);
  2. **equal shares:** every token keeps the same fraction of its gain;
  3. **hedging:** the reference's final predictions at a higher softmax temperature;
  4. **best code:** the reference's final read-out features through the rank-k map that best preserves its
     predictions (second-order KL, closed form), k matched — the analogue of the best d-number code;
  5. **water-filling** (rate–distortion): every token gives up min(gain, θ);
  6. **largest gains first:** the tokens with the smallest gains give up all of it;
  7. **frequent first:** tokens whose (previous token, token) pair is rarest in the counts give up all of
     their gain (ties share evenly).
- Score: share of the null's squared error removed, where the null is the reference's final loss plus a
  constant. Ceiling: the same score for the test model's independent run. 95% intervals by resampling the 96
  sequences (1,000 times, refitting every parameter).
- Learning time of a token: first reference checkpoint with at least half of its final gain.

**Predictions.**
- **F1 (main).** Learned first has the highest score for all four test models, and at least 1.5× the best
  rival's score for 14m, 31m and 70m.
- **F2 (order, not size of gain).** Tokens with gain above 1 nat in both reference runs, in ten bins of the
  independent run's gain: within a bin, the third that the reference learned earliest keeps a larger share of
  its gain than the third it learned latest (share = Σ(unigram − test loss)/Σ(unigram − independent reference
  loss)), in at least 9 of 10 bins for every test model.
- **F3 (not one run's quirk).** Learned first computed from the independent 410m trajectory scores within
  0.05 of the main one for every test model.
- **F4 (read-out width is not the limit).** At k equal to the test model's width, the best code has a mean
  loss at least 0.2 nats/token below the test model's, for 14m, 31m and 70m.
- **F5 (copying is learned early, so it is kept).** Within the same gain bins, tokens whose (previous token,
  token) pair already occurred earlier in the sequence keep a larger share than other tokens, in at least 8
  of 10 bins for every test model (a bin with fewer than 30 such tokens counts as a miss).
- **F6 (nearly all or nothing).** In 14m, the latest-learned third of those tokens keeps less than 30% of its
  gain and the earliest-learned third more than 70%.

Reported whatever happens: scores with mean absolute error instead of squared error, scores with each rule's
parameter chosen for least squared error instead of by the mean, retention by Pile domain, and each small
model's own trajectory (exploratory). If hedging or equal shares comes within 10% of learned first, I will say
that the timing adds little beyond "small models are less confident", whatever F1 says.

## Addendum G — 28 Dec, 13:30, technical only, before any reference checkpoint was scored on the test text
- Plain bfloat16 autocast failed the precision check fixed in `pythia/run_all.py` before any scoring (mean
  |bfloat16 − float32| per token on 8 separate validation sequences: 0.11 nats for 410m and 0.35 for 14m;
  limit 0.02). Most of the error comes from attention in bfloat16: with bfloat16 only in the four linear layers
  of each block ("lin16"; attention, layer norms, residual stream and read-out in float32) the error is 0.012
  for 410m and 0.020 for 14m (4 sequences).
- So: the four test models and their independent runs are scored in float32. Each 410m reference run uses lin16
  if it passes the same check (limit 0.02) on its own final checkpoint, otherwise float32.
- Seen so far: only the small models' mean losses on the test text (needed to place the extra reference
  checkpoints): 14m 3.525, 31m 3.141, 70m 2.897, 160m 2.531 nats per token. No rule has been scored.
- Independent runs found: the second seed of every size (pythia-14m-seed1 ... pythia-410m-seed1).
- Downloads use plain file requests instead of the Hub's API, which is rate-limited from this network.

## Addendum H — 28 Dec, 18:13, what small language models give up; written before any token-level analysis
Question: which tokens does Pythia-410m learn late, and where do small models fall short of what learned first
predicts? Seen so far (Addenda F, G and the review): retention by learning step, copying, domains, two frequency
controls, and rule scores along the small models' own training. Not seen: anything by kind of token, any
per-token residual from learned first, or any loss with shortened context.

**Set-up (fixed now; code in `pythia/tokens.py` and `pythia/phase3.py`, committed with this addendum).**
- Every predicted token gets one kind: copy, number, word piece, name, function word, other word, or symbol
  (definitions and order of priority in `pythia/tokens.py`). Knowledge = names and numbers; skills = copying,
  word pieces and function words.
- Long-range tokens: not copying, and the 410m model's final loss rises by more than 0.5 nats when its context is
  cut to the previous 64-127 tokens.
- Tokens: gains above 1 nat in both 410m runs (91,809). Early = half-learned by step 1,000; late = after 2,000.
- Residual of a small model = its final loss minus the learned-first prediction. Drift = its change from its own
  step 4,000 to the end, minus the change along the 410m path between the same two mean losses.
- Both are regressed on kind (or group) with fixed effects for gain decile, learning-time bin (by 1,000 / 2,000 /
  later), Pile domain and target-frequency tercile. 95% intervals resample the 76 documents 500 times.

**Predictions.**
- **H1 (what is learned late).** Late tokens have at least 1.5 times the share of names, numbers and long-range
  tokens that early tokens have, and at most 2/3 of the share of function words and word pieces.
- **H2 (small models lack knowledge).** Knowledge tokens have a higher residual than skill tokens (interval above
  0) for 31m, 70m and 160m.
- **H3 (long-range context is lost).** Long-range tokens have a positive residual (interval above 0) for all four.
- **H4 (late training adds no knowledge).** From step 4,000 to the end, knowledge tokens drift up relative to
  skill tokens (interval above 0) for 31m, 70m and 160m.
- **H5 (late training favours frequent tokens).** In the same drift, the most frequent third of target tokens
  drifts down relative to the rarest third (interval below 0) for 70m and 160m.

Also reported, without a pass mark: retention by kind for each model and for its learned-first prediction, and
how much the 14m model uses context beyond 64 tokens compared with the 410m.

## Addendum I — 28 Dec, 19:20, the universal path and where small models leave it; written before computing any of it
Question: how much of a small model's departure from learned first is systematic rather than training-run noise,
when does it appear, is it shared across sizes, and is it driven by a shortage of dimensions?

**Set-up (fixed now; code in `pythia/phase4.py`, committed with this addendum).**
- Residual r[S,s,p] = loss of small model S, training run s, minus learned first from the 410m path p at the
  small model's mean loss. Run 0 (original) is paired with path 0 and run 1 (PolyPythias seed 1) with path 1,
  so the two residuals share no training run. Their covariance is the systematic departure; it is reported as a
  share of the baseline's error (the 410m final loss plus a constant), beside the path's share and the noise.
- Dimension demand of a token for a model of width k = the 410m model's loss on it through its best rank-k
  read-out (closed form, Addendum F) minus its full loss.
- Tokens with gains above 1 nat in both 410m runs; 95% intervals resample the 76 documents.

**Predictions.**
- **I1.** For 31m and 70m the systematic departure is real (interval above 0) and between 5% and 30% of the
  baseline's error at the end of training.
- **I2.** It is shared across sizes: the departures of 31m and 70m, and of 70m and 160m, correlate (interval above
  0, runs and paths that share nothing), by at least half as much as the two runs of the same size do.
- **I3.** It grows during training: for 31m, 70m and 160m, the systematic variance at the end is at least twice
  that at the model's own step 4,000.
- **I4.** Dimension demand at the model's own width predicts the run-averaged departure (positive coefficient,
  interval above 0), with fixed effects for gain decile, learning time, frequency, domain and kind, for 31m, 70m
  and 160m.
- **I5 (replication of an effect already seen in Addendum H, so not a fresh test).** Frequent tokens depart
  downwards relative to rare ones (interval below 0) for 31m, 70m and 160m.

## Addendum J — 28 Dec, 19:24, do training runs remember what they learned early? Written before computing any of it
Question: the largest part of a small model's per-token departure from the universal path is specific to its
training run (Addendum I). In the toy processes, a narrow model locked in what it learned first, and a wide one
could catch up. Is a run's own behaviour likewise a memory of its early training, and does that memory fade
with size?

**Set-up (fixed now; code in `pythia/phase5.py`, committed with this addendum).**
- For each size (14m, 31m, 70m, 160m, 410m), the per-token difference between its two training runs (original
  and seed 1) at every step both have scored, means removed. Persistence at step t = correlation over tokens
  between the difference at step t and the difference at the end of training.
- Tokens with gains above 1 nat in both 410m runs; 95% intervals resample the 76 documents (same draws for
  all sizes).
- Also reported: the same with each run's position on the 410m path removed (small models), and with the part
  of the difference that is linear in token difficulty removed (one run being more confident overall).

**Predictions.**
- **J1 (lock-in).** For each small model, persistence at its step 4,000 is above 0.3 (interval above 0).
- **J2 (it fades with size).** Persistence at step 4,000 is higher for 14m than for 160m and than for 410m
  (intervals of the differences above 0), and across the five sizes it falls with size with at most one pair
  out of order.
- **J3 (it is early history, not late data).** For 14m and 31m, persistence at step 4,000 is at least half of
  persistence at step 64,000.

## Addendum K — 28 Dec, 19:55, does the starting point leave a lasting mark? Written before scoring any of these runs
Why: the run-to-run difference turns over during training (Addendum J: persistence from step 4,000 is about
0.05). That says a run's early per-token quirks do not last; it does not say whether its starting weights shape
what it ends up good or bad at, through choices made later. PolyPythias has 160m runs that share the original's
starting weights but see the data in another order, which separates the two.

**What the runs are (checked, `pythia/startcheck.py`: md5 of the first 4 KB of each of the first six weight
blocks, read by range requests).** data-seed 1 at step 0 has exactly the original's random weights; seed 1 does
not. weight-seed 1 at step 0 has other weights, but at step 1 (before any update; the learning rate starts at 0)
it has exactly the original's, so it trained from the original's start, as a recent paper also found
(arXiv 2610.30884, appendix A.4.1). At step 2 the original, data-seed 1 and weight-seed 1 all differ: their first
batches differ. So weight-seed 1 is used as a same-start run with its own data order.

**Set-up (code in `pythia/phase6.py`, committed with this addendum).**
- Same start, other data order: original, data-seed 1, data-seed 2, weight-seed 1 (6 pairs). Other start and
  other data order: each of those with seed 1 and seed 2, and seed 1 with seed 2 (9 pairs).
- Disagreement of a pair = half the variance over tokens of the difference of their per-token losses at step
  143,000. Lasting share of the start = 1 − mean same-start disagreement / mean other-start disagreement.
- Course: original vs data-seed 1 against original vs seed 1 at steps 128, 512, 2,000, 8,000, 32,000, 64,000.
- Tokens: gains above 1 nat in both 410m runs; 95% intervals resample the 76 documents. Also reported without
  document 37 and over all tokens.

**Predictions.**
- **K1 (no lasting mark).** The lasting share of the start is below 0.10, with the upper end of its interval
  below 0.20.
- **K2 (forgotten early).** At step 2,000, original vs data-seed 1 disagree at least 0.8 times as much as original
  vs seed 1.
- **K3 (same turnover).** At step 32,000, persistence of the same-start difference (correlation with its value
  at the end) is within 0.15 of the persistence of the other-start difference.

## Addendum L — 28 Dec, 19:58, one turnover clock for all sizes? Written before scoring the values it predicts
Seen so far (exploratory, after Addendum J): persistence curves for 14m, 31m and 410m, the 70m up to step 32,000,
and the 160m at steps 128 and 4,000. They look alike across sizes although the peak learning rates differ 3.3×
(1e-3 for 14m-70m, 3e-4 for 410m). Fitted on those 29 values (steps ≥ 2,000; `pythia/clock_fit.py`):
persistence = 0.870 · exp(−3.29e-5 · x), where x = learning-rate-weighted steps still to come (each step counts
its learning rate as a fraction of the peak; Pythia's warm-up and cosine decay to 10%); rms error 0.041. The same
form in plain steps fits a little worse (rms 0.058).

**Predictions** (each value within 0.10 of the curve):
- **L1.** 160m: 0.083 at step 8,000, 0.108 at 16,000, 0.177 at 32,000, 0.401 at 64,000, 0.689 at 100,000;
  70m: 0.401 at 64,000, 0.689 at 100,000.
- **L2.** The same-start 160m pair of Addendum K (original vs data-seed 1): 0.083 at 8,000, 0.177 at 32,000,
  0.401 at 64,000.
- Not a prediction: whether plain steps or learning-rate-weighted steps predict the new values better is
  reported, but the two curves differ by at most 0.07 here, so this test cannot settle it.

## Addendum M — 28 Dec, 20:01, is part of the disagreement made in the last few steps? Written before scoring them
The curve of Addendum L levels off at 0.87, not 1: read literally, 13% of the end-of-training disagreement
between two runs would be made in the very last steps. A pure slow clock (the same curve forced through 1)
puts 0.997 at one thousand steps before the end. Scoring the 14m and 31m runs (both seeds) at steps 120,000,
133,000, 138,000, 141,000 and 142,000 settles which (`pythia/phase5.py` computes persistence as before).

**Predictions.**
- **M1 (a fast part).** For both 14m and 31m, persistence at step 142,000 is below 0.95.
- **M2 (the slow part follows the curve).** For both, persistence at 120,000 and 133,000 is within 0.10 of the
  curve (0.795 and 0.841).
- Reported, not predicted: how much averaging each run's per-token losses over its last four checkpoints
  lowers the disagreement between the two runs.

## Addendum N — 28 Dec, 21:17, runs with the same start and the same data order. Written before scoring weight-seed 2
Seen so far (after Addendum K, exploratory): weight-seed 1 changes on the same tokens as the original far more
than any other pair does. Correlation over tokens of the per-token change between steps 100,000 and 143,000:
original vs weight-seed 1 0.51, against 0.12 for original vs seed 1 and 0.19 for weight-seed 1 vs seed 1; between
64,000 and 100,000, 0.16 against 0.01-0.03. Yet at step 100,000 the two disagree only a little less than unrelated
runs (0.279 against 0.300-0.312). The model cards say the weight-seed runs keep the original's data order; they
also restart from the original's weights (Addendum K; weight-seed 2 checked the same way just now: different at
step 0, the original's weights at step 1). If so, the original and the weight-seed runs differ only in
uncontrolled numerical details, and the question becomes how much of two runs' disagreement survives sharing
both the start and the data order.

**Set-up.** Score weight-seed 2 at steps 64,000, 100,000 and 143,000 (full context). Change = per-token loss at
the later step minus the earlier one; correlations over tokens with gains above 1 nat in both 410m runs, document
37 left out. Disagreement as in Addendum K. Code: `pythia/phase7.py`, committed with this addendum.

**Predictions.**
- **N1 (it shares the original's data order).** Between 100,000 and 143,000, weight-seed 2's change correlates
  with the original's at 0.3 or more, and by at least 0.15 more than with seed 1's. Between 64,000 and 100,000
  its correlation with the original's change exceeds that with seed 1's by at least 0.08.
- **N2.** Between 100,000 and 143,000, weight-seed 2's change correlates with weight-seed 1's at 0.3 or more.
- **N3 (sharing both still leaves most of the disagreement).** At step 100,000, original vs weight-seed 2 and
  weight-seed 1 vs weight-seed 2 each disagree at least 0.75 times as much as original vs seed 1.

## Addendum O — 28 Dec, 21:26, how fast do runs with the same start and data drift apart? Written before scoring
Addendum N suggests the weight-seed runs share both the original's start and its data order, and still end up
disagreeing 0.79-0.90 times as much as unrelated runs. Scoring weight-seed 2 early gives the course of that drift.
For comparison, the same-start, other-order pair (original vs data-seed 1) disagrees 0.11, 0.54, 0.76, 0.89 and 0.94
times as much as original vs seed 1 at steps 128, 512, 2,000, 8,000 and 32,000 (Addendum K).

**Set-up.** Score weight-seed 2 at steps 128, 512, 2,000, 8,000 and 32,000. Ratio = disagreement of original vs
weight-seed 2 over that of original vs seed 1 at the same step (tokens as in Addendum K; `pythia/phase7.py`).

**Predictions.**
- **O1.** At every one of those steps the ratio is below the same-start, other-order pair's.
- **O2.** At step 128 the ratio is below 0.05: with the same start and data, runs are nearly the same early on.
- **O3.** By step 8,000 the ratio is at least 0.6: most of the eventual disagreement exists without any
  difference in data.

## Addendum P — 29 Dec, 03:20, in the toy processes, does the recipe decide which belief a too-small model keeps?
Why: in Pythia, runs that share their start and data order end up nearly as different, token by token, as
unrelated runs. In the toy processes, a model with a one-dimensional stream must keep one of two beliefs
(experiment E5, the contest). Is that choice decided by the recipe, and by which part of it?

Seen before writing this: the E5 results already on file (seeds 600-611). In the hard contest each seed keeps the
same belief at almost every value ratio r from 0.85 to 3, although r changes the data the model sees. One check
run (seed 600, hard, r = 1) reproduced its E5 result exactly, twice.

**Set-up (`experiments/instability.py`, committed with this addendum).** Hard contest at r = 1 and r = 2, plain
contest at r = 1; seeds 600-623. For each seed: the base run; the same run with the least significant bit of one
starting weight flipped (a relative change of about 1e-7); the same starting weights with another data stream;
other starting weights with the same data stream; and, for four seeds, the base run again. A run keeps a belief
if its retention is above 0.5. Agreement = share of seeds where a variant keeps the same belief as the base run;
chance = the agreement expected from the base runs' split alone.

**Predictions (hard contest).**
- **P1 (the data does not decide).** With another data stream, the same belief is kept in at least 80% of seeds
  (both r pooled).
- **P2 (one bit does not decide).** With one bit flipped, the same belief is kept in at least 90% of seeds.
- **P3 (the start decides).** With other starting weights, agreement is within 0.15 of chance, at both r.
- **P4.** Replays are bit-for-bit identical.
The plain contest is reported without predictions.

## Addendum Q — 29 Dec, 03:40, what makes training sensitive to a one-bit change? Written before the runs
Why: in the toy contest a one-bit change at the start moved the final retention by about 1e-5, against about 1 for
another start: toy training at the default settings is stable. In Pythia, runs that share start and data end up
nearly as different as unrelated runs, and recent work ties sensitivity to the learning rate (arXiv 2611.28830).
If the learning rate is the switch, raising it should make the toy as sensitive as a language model.

**Set-up (`experiments/chaos.py`, committed with this addendum).** Plain process 0 (four beliefs, seven read-out
dimensions); widths d = 3 and d = 8; peak learning rates 0.5, 1, 2, 4 and 8 times the default 5e-3; 5,000 steps;
seeds 900-905. Per seed: base run, one flipped bit at the start, another data stream. Ratio = disagreement with
the base run (half the variance of the per-token loss difference over 32,768 evaluation tokens) over that of two
base runs with neighbouring seeds. Runs that diverge are left out.

**Predictions.**
- **Q1.** At the default learning rate, the one-bit twin's ratio is below 0.05 at both widths.
- **Q2.** The one-bit ratio rises with the learning rate at both widths (rank correlation at least 0.9 over the
  rates that do not diverge).
- **Q3.** At the highest rate that does not diverge, the one-bit ratio is above 0.3 for at least one width.

## Addendum R — 29 Dec, 03:57, can small models forecast what a larger one will get right? Written before running
Why: if being small is mostly being early, the direction in which each token's loss moves as small models get
better should keep going in larger models. For safety work that would mean forecasting, token by token, what a
larger model will get right, from smaller ones and a scaling-law estimate of its mean loss.

**Set-up (`pythia/forecast.py`, committed with this addendum).** Only 14m-160m runs (both seeds, every scored
step with mean loss at most 3.0) and the target's mean loss. Per token, a straight line of its loss against the
model's mean loss, read at the target's mean loss, shifted to the target's mean. Baseline: the 160m's best state
(step 100,000, both runs averaged), shifted the same way. Targets: the two 410m runs at the end. Skill = 1 − (sum
of squared errors of the forecast) / (that of the baseline). Tokens as before, document 37 out, losses capped at
20 nats. Also reported: the skill the other 410m run itself reaches (a ceiling set by run noise), and how well the
forecast ranks the tokens the 410m gets at least 1 nat better (area under the curve).

**Predictions.**
- **R1.** Skill at least 0.10 for the original 410m run.
- **R2.** Skill at least 0.10 for the 410m seed-1 run.
- **R3.** The forecast's per-token improvement over the baseline correlates with the actual improvement at 0.3 or
  more (original run).

## Addendum S — 29 Dec, 03:59, is the checkpoint-specific part a property of the PolyPythias runs? Written before scoring
The review of 29 Dec found that about three quarters of the checkpoint-specific part (Addendum M) comes from the
PolyPythias seed-1 runs, whose checkpoints move two to three times as much as the originals', and that their 14m
and 31m runs get worse after step 32,000 while the originals improve. A second PolyPythias run tests whether these
are properties of that family.

**Set-up.** Score pythia-14m-seed2 at steps 32,000, 64,000, 141,000, 142,000 and 143,000. Checkpoint-specific share
of a pair = 1 − correlation (over tokens, as in Addendum J) between the pair's per-token difference at step 142,000
and at 143,000.

**Predictions.**
- **S1.** The checkpoint-specific share of seed 1 vs seed 2 is at least 1.3 times that of original vs seed 1.
- **S2.** The 14m seed-2 run's mean loss over all tokens is higher at step 143,000 than at step 32,000.

## Addendum T — 29 Dec, 04:03, second course pairs for the drift of shared-recipe runs. Written before scoring
The courses in Addenda K and O rest on one pair each (original vs data-seed 1, original vs weight-seed 2, each
over original vs seed 1). Second pairs: original vs weight-seed 1 (same start and order) and original vs
data-seed 2 (same start, other order), each over original vs seed 2 (other start and order).

**Set-up.** Score weight-seed 1, data-seed 2 and seed 2 of the 160m at steps 2,000, 8,000 and 32,000. Ratios as in
`pythia/phase7.py` (frozen mask, all documents, no cap, as in Addendum O).

**Predictions.**
- **T1.** At each of the three steps, the second same-order ratio is within 0.1 of the first (0.52, 0.71, 0.79).
- **T2.** At each of the three steps, the second other-order ratio is within 0.1 of the first (0.76, 0.89, 0.94).
- **T3.** At each step the second same-order ratio is below the second other-order ratio.
