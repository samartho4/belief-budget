# What a transformer gives up when it cannot hold every belief

Samarth Sharma · December 2026

*How this was made: the experiments, code and text were produced by Claude (Anthropic), working as a research agent on Samarth's brief; the first person below is the agent's. Every prediction was committed to git before the data it predicts existed (see [`PREREG.md`](PREREG.md) and the commit history), and two independent agent reviews recomputed the results ([`reviews/`](reviews/)).*

## In short

**A transformer that is too narrow keeps the beliefs a wide one learns first, and drops the rest completely.** This rule predicted what was kept in 40 random processes with a mean error of about 0.1 on a scale from 0 to 1. When every belief is easy to compute, it is also the sensible choice, because the beliefs learned first are the ones that improve prediction most per dimension. When some are hard to compute it is not: useful beliefs that are slow to learn lose their place.

**The rule carries over to small language models.** A larger Pythia model, at the training step where its mean loss equals a small model’s, predicts the small model’s loss on each held-out token at least five times better than any rule for sharing out capacity. For 14m, Pythia-410m at that step does as well as a second training run of the 14m. Gains are not all or nothing in language models, but the small models keep about what that checkpoint has.

**What small language models lose is what larger ones learn late:** names, other content words and context from far back. They lose names and numbers no more than that predicts. Beyond it, the 31m to 160m models fall short at recalling earlier parts of the text, by 0.04–0.08 nats on the tokens that need it.

**What two runs of one model disagree about is made by training, not by the recipe.** Runs that share their starting weights and their data order end up disagreeing about single tokens 96% as much as unrelated runs; the shared recipe shows early in training and fades. A run’s quirks are rewritten throughout training, so its early checkpoints do not predict them. In a toy contest where a too-small model must keep one of two beliefs, at a gentle learning rate, it is the other way round: the starting weights decide, within the first few hundred steps.

- **Rate–distortion theory is not the right tool.** It counts bits, and a narrow model is short of dimensions. It also missed its pass mark when bits were made scarce on purpose.
- **Two beliefs can share a dimension, but only under conditions.** They must forget at similar speeds and be learned together, because an attention head averages everything in one direction over the past in the same way.
- **A narrow model can get stuck with the wrong belief.** Models with one dimension that had learned an easy belief first never gave it up for a hard one, even when the hard one was worth three times as much. They retained 25% of the available information where 67% was possible.
- **Probes can mislead in a specific way.** A belief that looks half-present can be a mixture that is fully present. A belief that was dropped usually leaves little or no trace.

The evidence is about 2,100 small transformers trained on synthetic processes whose beliefs are known exactly. Ten Pythia training runs, five sizes with two seeds each, were then scored on 98,208 held-out tokens. Several of my own predictions failed, and they are listed under Checks.

## The question, and what was already known

A transformer trained on a hidden Markov process carries the Bayesian belief about the hidden state in its residual stream ([Shai et al. 2024](https://arxiv.org/abs/2405.15943)). When the process is made of independent parts, it keeps one belief per part, in separate subspaces ([Shai et al. 2026](https://arxiv.org/abs/2602.02385)). In both papers the network had far more room than it needed: 64 dimensions for a 2-dimensional belief, and 48 to 480 for a 10-dimensional one. Language models never have that much room, so the useful question is what happens when the beliefs do not fit.

Two public replications have started on this:

- [llevadot11](https://github.com/llevadot11/belief-geometry-finite-capacity) finds that narrower models lose the oldest tokens first.
- [KyleJWright](https://github.com/KyleJWright/squeezing-belief-geometries) trains on two processes at once and finds that a narrow model drops one of them completely, “cheapest first”.

“Cheapest” is the open part. In a single pair of processes the belief that is dropped can be the one with the least loss per dimension, the least loss per bit, the smallest variance, or the one learned last, all at once. Shai et al. (2024) expected an adapted rate–distortion theory, which counts bits, to describe such approximations. Nobody had tested that. This study builds processes in which the candidate explanations disagree, and asks which one transformers follow.

## Set-up

**Process.** Each belief is about a hidden category with *n* possible values. At every step the category switches with probability ε and emits a symbol, which is wrong with probability *u*. A token is the tuple of symbols from 2 to 8 independent processes of this kind, encoded as one integer, so the model is never told that there are parts. With n = 3 this is close to the Mess3 process of the original paper. The exact Bayesian prediction is computable for every part, and five properties of a belief can be set separately:

| Property | Set by | What makes it scarce |
| --- | --- | --- |
| Value: how much it improves next-token prediction | u | nothing; this is what the loss rewards |
| Dimensions needed to state the prediction | n − 1 | a narrow residual stream |
| Bits needed | n, and how certain the belief gets | a noisy residual stream |
| Memory length | ε and u | attention: each head averages the past one way |
| Difficulty | showing the running sum of symbols (mod n) instead of the symbols | depth: neighbouring tokens must be compared before evidence can be added up |

The last row gives every belief a “hard twin” with the same value, dimensions, bits and memory.

**Both depth and width can be too small.** Wide two-layer models retain 99% of the available information on average in the easy processes (98% in the worst case). For the hard belief used below, trained alone, one layer never gets past 0.92, even at width 8, while two layers reach 0.99 at width 2. Its easy twin needs one layer and one number (0.98).

**Model.** A 2-layer, 4-head transformer trained on ordinary next-token prediction. Only the residual stream shrinks, from 8 numbers down to 1; heads and MLP keep their size. There is no LayerNorm and positions enter through attention scores, because both would use up dimensions. A GPT-2-style version is run as a check.

**Measure.** Retention is the share of a belief’s predictive information that survives in the model’s output. It is 1 when the model predicts that part exactly and 0 when it ignores it.

**Theories compared.** The rules, and every number that depends only on the process, were committed before the main runs:

- **Best d-number code:** the best predictor whose logits are a linear function of d numbers, computed from the process. It prices beliefs by value per dimension. The d numbers are themselves limited to linear functions of the exact log-odds. In the nine cases I checked, allowing any code would retain at most 0.006 more.
- **Rate–distortion:** the best split of a bit budget between beliefs, at the same total retained information as the model it is compared with.
- **Learned first:** beliefs in the order in which a separate wide model, trained on the same process, reaches half retention.
- **Largest belief variance:** the top principal components of the belief vector.
- **Most valuable first, equal shares:** simple rivals.

## A narrow model keeps what a wide model learns first

**One process, eight yes/no beliefs of falling value.** Each extra dimension buys one more belief, in order of value, and leaves the rest at zero. The dimension account predicts this all-or-nothing pattern. Rate–distortion predicts many beliefs held at partial strength.

![Three heatmaps of retention by belief and stream width: transformers and the best d-number code form a sharp staircase, rate-distortion a gradual one](figures/staircase.png)

Figure 1. Retention of eight yes/no beliefs (rows, by value) at widths 1 to 8. Transformers are means of three seeds. Rate–distortion is shown at the same total. The theory values were computed after these runs, because this process was left out of the frozen file by mistake; nothing is fitted.

**40 random processes.** Each has three or four beliefs whose sizes, values and memory lengths were drawn independently. In 24 of them every belief is easy to compute; in 16 some are hard. Models of width 1 to 6 were trained on each (433 models), and every theory had to say how much of each belief would be kept.

**When all beliefs are easy, two accounts work.** The best d-number code has a mean error of 0.08. It is computed from the process alone, with nothing fitted. “Learned first” ranks beliefs by the order in which a separate wide model picks them up, and its error is 0.09. The two nearly coincide here, because what helps most per dimension is also learned fastest (rank correlation 0.92). Rate–distortion, belief variance, total value and equal shares are off by 0.18 or more.

**When some beliefs are hard, only “learned first” survives.** Its error stays at 0.10, while that of the best d-number code rises to 0.32. Hard beliefs that the ideal code would keep are actually kept in 21% of cases, easy ones in 99%. (Belief variance also looks better here, but only because its read-out cannot use hard beliefs, so it always predicts that they are dropped.)

![Bar charts of prediction error for seven theories on easy and on mixed processes; learned first is low in both](figures/currency.png)

Figure 2. How far each theory’s predicted retention is from what the models kept.

This is not what I set out to show. My main hypothesis was that the best d-number code would beat every rival by a factor of 1.5 on the easy processes. It failed, because of the rival that turned out to be the better rule.

For easy beliefs the ideal code also predicts the total: models retain on average 0.03 less of the available information than the ideal, and never more than it. They depart from it in two ways:

- **Whole dimensions.** The ideal code often splits a dimension between two beliefs. Models mostly do not, so a simpler rule that gives each belief whole dimensions does as well (0.08). The sharing experiment below shows why.
- **Tight fits.** From width 6 on, the eight-belief models hold one or two beliefs fewer than they have room for. Training four times longer closes the gap at width 6 and leaves one belief missing at width 8; doubling the heads does not help. With 14 dimensions they hold all eight, and 99% of the information about a process with 256 joint states.

## Narrow streams count dimensions, not bits

This test pairs a belief about a 2-way category with one about a 12-way category. Stating the 12-way prediction takes 11 dimensions but fewer than 4 bits, so the two accounts disagree about what to give up. By dimensions, the 2-way belief should be kept first. By bits, almost the whole budget should go to the 12-way belief until about half of all the information is in.

**Scarce dimensions.** Narrow transformers follow the dimension account. Width 1 keeps the 2-way belief almost perfectly and none of the other in 4 of 5 models, and every further dimension buys a slice of the 12-way belief. The best d-number code predicts retention with a mean error of 0.07. Rate–distortion, given the same total, has an error of 0.46.

This holds for a linear read-out, which is what transformers normally have. With an extra MLP between the stream and the output, the 2-way belief is still kept first at widths 1 and 2. From width 3 the MLP can unpack the 12-way category from a few numbers, and the order reverses (0.55 for the 2-way belief, 0.81 for the 12-way one).

**Scarce bits.** The same process was then run through a 16-number stream with added noise. The choice does change: at the same total, these models keep only 0.24 to 0.41 of the 2-way belief, where narrow ones keep 0.99. But rate–distortion does not predict by how much. Its error is 0.14, above the 0.12 I had fixed as a pass mark, and simply assuming that both beliefs keep the same share does better (0.06). Training four times longer did not change this. The theory assumes ideal coding over long blocks, whereas a network must code each position by itself.

![Retention of the 2-way belief against retention of the 12-way belief for narrow and for noisy streams, with the paths predicted by each theory](figures/scarcity.png)

Figure 3. What is kept when dimensions or bits are scarce, on the same process. Blue numbers are stream widths. Orange numbers are signal-to-noise ratios: total signal power over 16 dimensions with unit noise in each, so 8 means 0.5 per dimension. Dots are means of five seeds. The one width-1 seed that kept the other belief is shown separately.

So rate–distortion theory is not a good guide in either case. It counts the wrong thing when dimensions are scarce, and it is too idealised when bits are.

## Two beliefs can share a dimension if they forget at similar speeds and are learned together

The best one-number code for two equally valuable beliefs stores their sum or their difference, and keeps about half of each. Transformers with a one-number stream do this when both beliefs have equally long memories (7 of 8 models). As the memories diverge the weaker belief fades. At a 12-fold difference its retention is 0.03 or less in 7 of 8 models.

![Retention of the weaker belief falls with the memory difference in one-number streams and follows the one-filter limit; it stays near one half when 8 numbers are read out through one](figures/sharing.png)

Figure 4. Retention of the weaker of two equally valuable beliefs. Left: trained from scratch, 8 seeds per condition. Right: one- and two-layer models that already shared two beliefs with equal memories, after 5,000 more steps with the memories changed.

**The output is not the reason.** Give the same models 8 numbers in the stream but still read them out through one, and both beliefs come back at every memory difference (orange).

**Attention is the reason.** A head applies one set of weights over the past to everything written in a direction. Two beliefs in one direction are therefore averaged with the same memory, and if that is wrong for one of them, its evidence is lost. The blue line is the best that any one-number stream with one such filter can do. It is computed from the process, and nothing is fitted. Most models lie on it or just below it up to a 7-fold difference. Beyond that they drop the weaker belief altogether, although the limit would still allow a little sharing.

**Arriving first also matters, but does not explain this.** The reviewer of a draft suggested that whichever belief is learned first simply locks the stream. That effect is real: after 2,000 steps with only one belief present, none of 48 models shared, not even with equal memories. I had predicted that they would. Two tests show that it is not what makes unequal pairs fade:

- In unequal pairs the two beliefs are naturally learned within 7 steps of each other. It takes a head start of about 200 steps to lock the stream.
- Models that already shared two beliefs had the memories changed under them (right panel). At differences of 3.4-fold or more, the weaker belief fell to within 0.05 of the limit or lower in 60 of 63 cases. With the memories left alone, sharing survived in 21 of 21.

Further checks:

- **Who shares with whom.** Take four equally valuable beliefs, two slow and two fast, and two dimensions. The output does not care which ones pair up. Of 16 models, 7 kept all four beliefs, and in all 7 slow shared with slow and fast with fast. This was predicted before the runs. With four equal memories, no pairing was preferred.
- **More layers.** Each layer can add a filter. None of 20 one-layer seeds beat the one-filter limit. With two layers 6 of 20 did, and with three layers 7 of 20.
- **Where a dropped belief goes.** In the 19 one-number models that dropped a belief completely, the token embedding already ignores its symbol (at most 0.14% of the embedding’s variance).

## A belief that is hard to compute can lose its place, whatever it is worth

Here one dimension is available for two beliefs, a slow one and a fast one. The slow one comes in two versions with identical value: easy, or hard (its twin that needs neighbouring tokens compared first).

**Between easy beliefs, value decides.** The share of models that keep the slow belief rises from 0% when it is worth half as much as the fast one to 100% when it is worth twice as much.

**When the slow belief is hard, its value barely matters.** The share only moves from 17% to 42% over the same range, and reaches 58% at five times the value. Seven of 12 random initialisations make the same choice across that whole tenfold range.

![Share of models keeping the slow belief against its relative value: steep when it is easy, nearly flat when it is hard, and decided by training order after a head start](figures/contest.png)

Figure 5. Share of width-1 models that keep the slow belief, 12 seeds per point. In the middle and right panels one belief was trained alone for the first 2,000 steps.

**What decides then is who comes first.** After 2,000 steps with only the fast belief present, a hard latecomer worth two or three times as much took over in 0 of 24 models. An easy latecomer with the same value took over in 24 of 24, though in none of 12 when it was worth only 1.2 times as much. After 2,000 steps with only the hard belief present, all 24 kept it. This lock-in is a matter of width: in a stream of 8 numbers, the same head start for the fast belief did not stop the hard one from being learned (12 of 12, retention at least 0.99).

So a one-number stream can hold the hard belief, but often never gets there. At three times the value, models that settle on the fast belief retain 25% of the available information, and models that were shown the hard one first retain 67%. Training almost six times longer changed nothing in 8 of 8 models.

Wider streams show the same order. With two easy beliefs and a third worth at least twice as much as either, an easy third is kept at width 1 in 8 of 8 models. A hard third is kept in none of 16 at width 1, in 6 of 16 at width 2, and in all from width 3 on.

My reading is that in a wide stream the circuit for the hard belief can form beside the easy one. In a full stream the easy belief has to be given up first, and every step in that direction raises the loss. That is an interpretation; the experiments show the lock-in, not its cause.

## A small language model keeps what a larger one learned first

In Pythia, the best of seven rules for a small model’s loss on each held-out token is a larger model at the training step where the two have the same mean loss. Pythia-410m at that step predicts the 14m model as well as a second training run of the 14m does, and every rule for sharing out capacity does at least five times worse. Allowing for the noise in both training runs, it gets 85%, 77% and 72% of the way to a perfect prediction for 14m, 31m and 70m.

[Pythia](https://arxiv.org/abs/2304.01373) trains every size on the same data in the same order and keeps 154 checkpoints of each run, so what a larger model learns first can be read off directly. I scored 98,208 tokens of held-out Pile test text from 76 documents. The small models are Pythia 14m, 31m and 70m (six layers; widths 128, 256 and 512) and 160m (12 layers, width 768) at the end of training; the reference is Pythia-410m at 25 checkpoints.

Each rule predicts every token’s loss from the 410m model and has one free number, set so that its mean equals the small model’s. The score is the share of squared error removed, compared with the 410m model’s final losses plus a constant: 1 is perfect, 0 is no better. A [second training run](https://arxiv.org/abs/2503.09543) of each small model, with its own seed and data order, shows how much two runs of the same model disagree. Predictions and pass marks were committed before any Pythia data was downloaded.

![Bar charts for Pythia 14m, 31m, 70m and 160m: learned first removes 0.74, 0.66, 0.60 and 0.28 of the per-token error, close to a second training run of each small model; every other rule removes 0.12 or less, and three do worse than the baseline.](figures/pythia_rules.png)

Figure 6. Share of each small model’s per-token squared error that each rule removes, on 98,208 held-out tokens. Blue: Pythia-410m at the step where its mean loss equals the small model’s (steps 1,321, 1,876, 2,665 and 7,160). Dashed: a second training run of the same small model. Lines: 95% intervals from resampling the 96 sequences.

The rules that share out capacity fail. Equal shares of every token’s gain removes at most 12% of the error, and rate–distortion (every token gives up the same amount, capped at its gain) at most 3%. Small models are not just less confident either: raising the temperature of the 410m model removes at most 1%.

Giving up the smallest gains first, or the rarest word pairs first, does worse than the baseline. So does the best k-number read-out of the 410m model, computed in closed form (more on this below).

Part of learned first’s edge comes from blending two neighbouring checkpoints, which averages out noise. The nearest single checkpoint scores 0.61, 0.64, 0.55 and 0.25, still at least five times any rival. This check and those marked “after review” below were added after an adversarial review of a first draft.

The match does not come from the shared data order. Learned first taken from a second 410m run, with its own seed and data order, scores within 0.02 of the original for every small model. Nor is the 410m model special: the 31m, 70m and 160m models, at the step where their mean loss equals the 14m’s, predict the 14m at least as well (0.76, 0.78 and 0.77, against 0.74; after review).

Order matters beyond the size of a gain. Among tokens with similar gains, the third that the 410m model learned earliest keeps more of its gain than the third it learned latest, in all 10 gain bins for every small model. This also holds within ten groups of similar word-pair frequency inside each gain bin (98 to 100 of 100 cells per model; after review), so it is not just that frequent patterns are learned first.

Copying is kept as well. Tokens that repeat a word pair from earlier in the same text keep more of their gain in all 10 bins (14m: 91–95%, against 66–74% for other tokens), even for word pairs never seen in the 31 million counted tokens (93% against 55%).

![Line chart: tokens that Pythia-410m half-learned by step 1,000 keep 84 to 98 percent of their gain in every small model; tokens learned later keep less, down to 16 percent (14m), 21 percent (31m), 39 percent (70m) and 69 percent (160m) near step 6,000. Dashed lines for the 410m model at the matched step lie close to each small model's line, a little below it for 31m and 70m on the latest tokens.](figures/pythia_curve.png)

Figure 7. Share of its gain over a unigram model that each small model keeps (solid), by the checkpoint at which Pythia-410m first had half of its final gain on the token. Dashed: the same share for Pythia-410m at the step where its mean loss equals the small model’s, which is the learned-first prediction; triangles mark that step. Tokens with gains above 1 nat in both 410m runs.

In a language model, gains are not all or nothing, and learned first predicts that too. 81% of tokens are half-learned by step 1,000, before any small model’s matched step, and keep 84–98% of their gain. Later tokens keep less the later they were learned, close to what the 410m model had at the matched step: for 14m, 51% against 49% on tokens learned between steps 1,000 and 2,000.

I had predicted that 14m keeps under 30% of the latest-learned third; it keeps 60%, and the 410m checkpoint 59%. The threshold was mis-set: 42% of that third is half-learned by step 1,000. 31m and 70m keep somewhat more than predicted on the latest tokens (70m near step 6,000: 39% against 23%).

Along their own training, the small models follow the larger model closely at first and drift away later (not planned in advance). At step 512, the 410m model at matched loss predicts each of them at 0.90–0.95. At the end it is 0.74 for 14m and down to 0.28 for 160m, whose loss rises again late in training.

Whether the width of the read-out limits small models is still open. The closed-form best read-out of the 410m model through 128 dimensions loses 4.71 nats per token, more than the whole 14m model (3.52), so my prediction that width is not the limit failed. But the closed form is a second-order approximation, accurate only near the full model; a trained bottleneck would do better, and [Godey et al. 2024](https://arxiv.org/abs/2404.07647) argue that a narrow output layer does limit small Pythia models.

[Xia et al. 2023](https://arxiv.org/abs/2212.09803) saw something similar in OPT checkpoints: at the same perplexity, models of different sizes improve on similar tokens. Here the comparison uses the small models’ final checkpoints and sets learning order against capacity rules.

Limits of this test: one reference size and one sample of text (resampling documents instead of sequences widens the intervals but changes no comparison). The Pile copy used leaves out the copyrighted parts. The 410m runs used bfloat16 in their linear layers, which moves per-token losses by 0.004 to 0.013 nats on average (checked against float32 on separate text, at steps 2,000 and 143,000).

Learned first describes a small model as a larger model’s past much better than it forecasts that model’s future, token by token. I tried to forecast what the 410m model gets right beyond the 160m, using only the smaller models and the 410m’s mean loss. A straight-line extrapolation per token did worse than copying the 160m (skill −0.29; I had predicted at least +0.10). Its direction was right: its predicted gains correlate 0.23 with the actual ones, and the step from 70m to 160m, taken from runs that share nothing with the baseline, correlates 0.18–0.23. But with two runs per size the per-token trends are noisy and the straight line overshoots: shrunk by a factor chosen on the other 410m run, the forecast reaches only +0.05, where a perfect forecast of the 410m’s expected loss would reach about 0.74.

## What a small language model gives up

What small language models lose is mostly what the 410m model learns late: names, other content words and context from far back. They lose names and numbers no more than learned first predicts. Beyond it, the clearest shortfall is in recalling earlier parts of the text, in the 31m, 70m and 160m models.

I sorted the 91,809 tokens with clear gains into seven kinds from their text: copying from earlier in the sequence, numbers, word pieces, names (capitalised words mid-sentence), function words, other words and symbols. A token counts as long-range if it is not copying and the 410m model does more than 0.5 nats worse on it when its context is cut to the previous 64–127 tokens (8% of tokens). Five predictions were committed before any of this was computed, and a second review then checked the results.

![Left: among tokens Pythia-410m learns late, long-range tokens are 3.8 times and names 3.5 times as common as among tokens it learns early; copying is 0.12 times as common. Right: only long-range tokens sit clearly to the right of zero for every small model, meaning the small models lose more on them than learned first predicts.](figures/pythia_kinds.png)

Figure 8. Left: share of each kind among tokens Pythia-410m half-learns after step 2,000, relative to its share among tokens it half-learns by step 1,000. Right: how much more each small model loses than learned first predicts, at equal gain, learning time, domain and frequency, compared with other words (for long-range tokens: compared with tokens of the same kind that need no long context). As pre-registered, this uses the main 410m run and all documents; the text gives the values without one machine-generated page and with the independent run. Lines: 95% intervals from resampling documents.

Tokens the 410m model learns late are mostly content words and context from far back. Compared with tokens it learns by step 1,000, those it half-learns after step 2,000 hold 3.8 times the share of long-range tokens and 3.5 times the share of names; copying is almost all learned early (0.12 times). Numbers rose 1.7 times, but only because of one machine-generated JSON page that makes up 11% of the test text; without it, 1.1 times.

Two parts of that prediction failed: function words fell to 0.73 times rather than below two thirds, and word pieces rose to 2.2 times instead of falling.

Small models lose names and numbers no more than learned first predicts. At equal gain, learning time, domain and frequency, the two together are no further from the prediction than copying, word pieces and function words (the intervals end at +0.003 to +0.021 nats), so my prediction that they would be was wrong for all three models tested. Names on their own have intervals too wide to judge (up to +0.3 nats).

Beyond its loss level, a small model falls short on context from far back. On long-range tokens, 31m, 70m and 160m lose 0.04, 0.08 and 0.05 nats more than learned first predicts, with learned first taken from the independent 410m run and the JSON page left out (intervals above zero; larger with the page). The shortfall is largest on tokens that appeared earlier in the text, beyond the last 64–127 tokens and without the same neighbour; 14m shows none once the independent run is used.

The smallest model uses far context almost only for exact repeats. Cutting its context costs the 14m model 0.81 nats on exact repeats but only 0.09 on tokens seen earlier with another neighbour and 0.03 on new ones; for the 410m model the last two are 0.19 and 0.10. This was not planned in advance, and part of the gap is simply that the 410m model is better.

There are smaller departures too: 160m loses 0.05 nats more than predicted on exact repeats, and 14m and 160m depart in opposite directions on frequent tokens. My predictions for late training (knowledge and frequency) failed, and those results change a lot without the JSON page, so I draw nothing from them.

## What two training runs of the same model disagree about

**Two training runs of one model disagree about single tokens almost as much when they share their starting weights and their data order as when they share nothing.** The shared recipe shows early in training and fades. What a particular run is unusually good or bad at is rewritten throughout training, so its early checkpoints do not show it; the lock-in of the toy processes does not appear.

Most of what learned first misses is this run-to-run disagreement. I compared each small model’s two runs (the original and PolyPythias seed 1) with two independent 410m paths. With extreme losses capped and the machine-generated JSON page (document 37) left out, the part of the departure that both runs share is 6.5–8.4% of the baseline’s error at the end of training (0.07–0.36 nats² per token), and the part they do not share 18–55%; of that, the small models’ own run-to-run part is 12–30% and the rest is the 410m reference’s own noise. Measured from the 410m’s final state, the 410m’s own path covers 84–91% of the reproducible distance, though for the 160m only 51–79% when an earlier 410m state is the anchor. What remains is a reproducible departure from the path. It includes the effect of size, but also of where the small model’s training ends (its learning rate is fully decayed, while the matched 410m states are near peak rate) and of interpolating between the 410m’s checkpoints. The two runs’ departures from the path correlate only 0.12–0.32. Only the 160m’s shared departure clearly keeps growing late in training.

A run’s quirks are not fixed early. I predicted they would be, as in the toy processes, and the prediction failed at every size. The correlation over tokens between two runs’ per-token difference at step 4,000 and at the end is 0.02–0.06. It climbs steadily, to 0.11–0.17 at step 16,000, 0.19–0.27 at 32,000 and 0.33–0.45 at 64,000. This holds with extreme losses capped, without document 37, with the end point averaged over four checkpoints, and on tokens both runs had already learned by step 4,000. The sizes move together until step 32,000 and then spread. The pace does not follow the learning rate: the 410m’s peak rate is a third of the 14m’s, and a clock in the learning rate actually applied fits about three times worse than a curve in plain steps. A curve I fitted in learning-rate-weighted steps predicted six of seven later values within 0.10, but averaging the sizes already seen at the same step does as well.

Each checkpoint also carries a part of its own. Late checkpoints 1,000 or 22,000 steps apart are about equally alike (14m: 0.86 and 0.83), so about 14% (14m) to 19% (31m) of the disagreement belongs to one checkpoint and no other. About three quarters of it comes from the PolyPythias runs, whose checkpoints move two to three times as much as the originals’. Those runs also get slightly worse after step 32,000 while the originals keep improving, so the two families are not interchangeable. A second PolyPythias 14m run, scored to test this, behaves the same: its checkpoints move three times as much as the original’s, it is worse at the end than at step 32,000, and two PolyPythias runs share less between neighbouring checkpoints (21% specific to one checkpoint) than the original does with either (13–14%).

Neither the start nor the data order settles much of what remains. PolyPythias has 160m runs that start from exactly the original’s weights, which I checked by reading the weights. The data-seed runs see the data in another order. The weight-seed runs, despite the name, also keep the original’s data order (Tang et al. 2026): between steps 64,000 and 100,000 their per-token changes move with the original’s (correlation 0.16–0.19, against 0.01–0.03 for seed 1). As a share of unrelated runs’ disagreement, a run with the same start and data order disagrees 0.05 at step 128, 0.52 at 2,000, 0.71 at 8,000, 0.82 at 64,000, 0.89 at 100,000 and 0.96 at the end. A run with the same start but another order disagrees 0.11 at step 128, 0.76 at 2,000, 0.89 at 8,000, 0.93 at 64,000 and also 0.96 at the end. A second pair of each kind, scored afterwards to check (original against weight-seed 1, and against data-seed 2, each over original against seed 2), follows the first within 0.05 at steps 2,000, 8,000 and 32,000. So sharing the start leaves about a 4% mark by the end, and sharing the data order adds nothing by then. Summers and Dinneen (2021) found the same kind of instability in image classifiers, where changing one bit of one starting weight gives nearly as much variety as a new seed. Two recent studies of language models agree: reruns of 1B models with the same seed and data differ almost as much as different seeds in which jailbreaks break them (arXiv 2610.34074), and a tiny perturbation part-way through pretraining grows rather than fades (arXiv 2611.28830). What Pythia adds is the course over a whole training run, token by token.

Two runs disagree most where the models are least sure. At equal difficulty, function words are disagreed on about half as much as other tokens, or less; the low disagreement on copied tokens comes from their being easy.

The late slump of the 70m and 160m models, whose loss rises by about 0.03 nats near the end (also seen by Godey et al. 2024), is mostly local. A quarter (70m) to a third (160m) of it is lost use of text further back than 64–127 tokens; the rest also appears with short context. In the slumping 160m runs, rare byte-fragment tokens blow up at the last checkpoint: on 28 of them the original’s mean loss goes from 3.0 to 6.8 nats.

![Two panels. Left: correlation of two runs' per-token difference with the difference at the end, rising from near 0 at step 2,000 to about 0.8 near the end, similar for all five sizes until step 32,000. Right: disagreement of 160m runs that share a start, or a start and a data order, as a share of unrelated runs' disagreement, rising from 0.05-0.11 at step 128 to about 0.96 at the end; a second pair of each kind follows the first closely.](figures/pythia_turnover.png)

Figure 9. Left: correlation between two runs’ per-token difference at each step and at the end, one line per size (original against PolyPythias seed 1). Right: disagreement of 160m runs that share a start (orange) or a start and a data order (blue), as a share of unrelated runs’ disagreement at the same step. Solid lines: original against data-seed 1 and against weight-seed 2, each over original against seed 1; dashed: original against data-seed 2 and against weight-seed 1, each over original against seed 2. Hollow points: all pairs of each kind, losses capped at 20 nats, document 37 left out; bars: the range when any one run is left out.

The toy processes behave the opposite way, at least in one setting. In the one-dimensional contest of experiment E5, at the default learning rate, the starting weights decide which of the two beliefs is kept. Another data stream never changed it, in 24 starting points each tested on three related processes; a flipped bit in one starting weight never changed it either, though in 14 of 72 runs the flip left the model’s predictions untouched altogether. With other starting weights, agreement was consistent with chance (0.42–0.71, against 0.56–0.74 expected from the splits, about ±0.2 with 24 seeds). The contest is already decided at the first check, after 250 of 7,000 steps. So in this contest the start settles what is kept almost at once, while a language model’s quirks are settled by neither its start nor its data and keep changing. The difference may lie in the kind of choice: one discrete choice between two beliefs, against many small continuous ones. It is not a property of toy training in general: in a four-belief toy, another data stream does change how a narrow model shares its dimensions in some seeds.

Turning up the learning rate makes the toy sensitive. On a toy process with four beliefs, a one-bit change at the start leaves almost no trace at the default rate (about 0.015 nats per token, at both widths tried). At eight times the default, the wide model’s one-bit twin ends 0.38 as different as an unrelated run, and the narrow model’s twin ends in a different configuration in 2 of 6 seeds; another data stream gives 0.44 (narrow) and 0.83 (wide) of an unrelated pair. A higher peak rate also means more learning-rate time and noisier steps, so these runs cannot say which of the three matters. Even so, the toy stays short of Pythia, where runs sharing start and data end at 0.96. A wide enough toy model also shows what being big enough means: every seed ends near the same predictor, with disagreements about 20–65 times smaller than when the model must give beliefs up.

For this report’s question, this splits a small model’s behaviour on single tokens three ways: what any model passes through on its way to the same loss (learned first); what reproducibly separates it from that path, a smaller part, mostly about recalling earlier text, which includes the effect of its size but also of where its training ends; and what its own run made of training, which rerunning the same recipe would mostly not reproduce. Only the first two can be about being small.

## What this means for probing

- **In practice a dropped belief is gone, not hidden.** The eight-belief models had dropped a belief in 93 cases. A linear probe on all layers together never found more than R² = 0.05 for any of them.
- **A probe score says what can be recovered, not what is used.** One-number models are less clean: in 10 of 19 cases a faint trace of the dropped belief could be recovered from the layers together (R² up to 0.41), although the output ignores that belief completely.
- **A half-readable belief can be something else, fully represented.** In the 23 one-number models that share, probes for either true belief give R² of about 0.49, which looks like two weak representations. A probe for the predicted mixture (sum or difference, whichever fits better) gives 0.99. The model holds one thing precisely, and it is not one of the two concepts. With all layers concatenated the picture blurs: in 5 of the 23, a true belief is readable above R² = 0.7.
- **Write down what to expect first.** Rank candidate beliefs by the order in which a larger model learns them, or by value per dimension if all are easy to compute. Expect mixtures among beliefs that forget at similar speeds. Treat beliefs that need several steps of computation as possibly missing, however useful they would be.

## Checks

**Independent replication.** A separate agent rebuilt the central experiments from a written specification, without access to my code, results or expectations. Every pattern reappeared, with some differences in how often.

| Condition | This study | Replication |
| --- | --- | --- |
| 2-way/12-way pair, width 1: 2-way belief kept above 0.9 | 4 of 5 | 5 of 11 |
| Same: a slice of the 12-way belief kept instead | 1 of 5 | 3 of 11 |
| Same pair, width 4: retention of 2-way, 12-way | 0.99, 0.43 | 0.97, 0.36 |
| Same pair, noisy stream, signal-to-noise 8 | 0.58, 0.70 | 0.57, 0.70 |
| Equal memories, one-number stream: both kept | 7 of 8 | 6 of 6 |
| 12-fold memory difference, one-number stream: one dropped | 7 of 8 | 6 of 6 |
| Same, 8 numbers read out through one: both kept | 8 of 8 | 6 of 6 |
| Hard belief worth twice as much: kept | 5 of 12 | 2 of 16 |
| Same, after a 2,000-step head start | 12 of 12 | 15 of 16 |

**Adversarial review.** A second agent recomputed the numbers and attacked the claims. It found a condition I had under-reported, a rival that beats rate–distortion under noise, and another explanation for sharing. The start-from-sharing test, the wide-stream head start and extra seeds were run because of it.

**Other settings.** More heads, one or three layers, a wider MLP, longer training, larger batches or a lower learning rate leave the error of the best d-number code at 0.10 to 0.12 on easy processes.

**GPT-2-style models** (LayerNorm, learned positions) need about two extra dimensions. Where some beliefs are hard, the main rule holds: “learned first” has an error of 0.07 and the best d-number code 0.47. On easy processes it is weaker (0.19), and there the best d-number code and rate–distortion are tied (0.11 each). On the 2-way/12-way pair, 11 of 15 models keep the 2-way belief and 4 drop it entirely.

**Pythia.** Six predictions were written down before any Pythia data was downloaded. Four passed: the main comparison, learning order within gain bins, the second 410m run, and copying. Two failed and are listed below; [`OUTCOMES.md`](OUTCOMES.md) has every number. A second agent then attacked the draft of that section. It found three claims that went too far: a “noise ceiling” that was not one, the 410m model being special, and small models keeping late tokens beyond what learned first predicts. The section was corrected.

**What small models give up.** Five more predictions were frozen before the token-level analysis. One passed (long-range tokens are further from learned first, for all four models), one passed in part (names and long-range tokens are learned late; function words and word pieces not as predicted), and three failed (knowledge beyond learned first, and two about late training). A second review found that one machine-generated page drove the numbers result and half of the long-range result for 31m and 70m, and that the 14m long-range result depends on which 410m run is used. The section reports the checked values.

**What runs disagree about.** Twelve addenda (I to T) froze 36 predictions before the data they predict was scored. Twenty-one passed (I1, K1, K3, L2, M1, M2, N3, O1, O3, S1, S2, T1–T3, and all seven on the toy, P1–P4 and Q1–Q3; Q2 met its mark of 0.9 exactly, although the frozen code printed a fail through rounding), two held for some models only (I3, I4), and thirteen failed (I2, I5, J1–J3, K2, L1, N1, N2, O2, and all three on forecasting a larger model, R1–R3). A second agent recomputed everything from the saved losses and found five problems, all fixed in the text above. One byte-fragment token, with a loss of 308 nats in one run, had decided K1 and the premise of Addendum N. The weight-seed runs share the original’s data order. The learning-rate clock is not tested by these data. The part of the disagreement that belongs to one checkpoint is mostly one family’s checkpoint noise. The 70m’s late growth of its systematic departure is the JSON page. Variance-type numbers are now given with losses capped at 20 nats and document 37 left out, and with the range when any one run is left out, since runs, not documents, are the main uncertainty. A further review, of the toy tests, the forecast and the split of what small models get wrong, found the arithmetic right and several readings too strong. Those are corrected: the forecast’s direction is right and only its size fails; the toy’s “start decides” holds for the one-dimensional contest at the default learning rate; and the shares depend on which 410m state they are measured from.

**Predictions that failed.** Each had been written down with a pass mark:

- Every rival is at least 1.5 times worse than the best d-number code on easy processes. “Learned first” was only 1.2 times worse.
- Rate–distortion has an error of at most 0.12 under noise. It was 0.14.
- The more valuable of two easy beliefs is kept in at least 90% of models once it is worth 1.5 times as much. It was 83%.
- Beliefs with equal memories share in at least 75% of runs even if one has a head start. None did.
- Old bits in the random-access memory have a mean R² below 0.1. It was 0.18 and 0.23, and a longer register did not lower it.
- GPT-2-style models keep the 2-way belief first at the smallest width. One of three did.
- The best k-number read-out of Pythia-410m, at a small model’s width, loses at least 0.2 nats per token less than the small model. In closed form it lost 1.19 and 0.54 nats more for 14m and 31m, and only 0.14 less for 70m.
- Pythia-14m keeps under 30% of the gain on the third of tokens that the 410m model learned latest. It kept 60%, as the 410m checkpoint at the matched step does (59%); the threshold was mis-set.
- Small models lose names and numbers more than learned first predicts, compared with copying, word pieces and function words. They do not: the intervals end at +0.003 to +0.021 nats.
- Late in training, 31m to 160m gain less knowledge than the 410m path, and 70m and 160m tilt towards frequent tokens. Neither held.
- A run’s per-token quirks are fixed early, with a correlation above 0.3 between step 4,000 and the end. It was 0.02–0.06 at every size, and the two related predictions (it fades with size; it is early history) failed too.
- Small models’ systematic departures are shared across sizes. The 31m and 70m share theirs; the 70m and 160m barely do (0.07). Dimension demand predicts the departure only for the 160m.
- A shared start is forgotten by step 2,000 (at least 0.8 of unrelated runs’ disagreement). It was 0.76, from one pair only.
- One curve predicts every new turnover value within 0.10. Six of seven, no better than averaging the sizes already seen.
- Runs with the same start and data order change together late in training (0.3 or more). That mark was set on a value one token had inflated; they do change together mid-training.
- Runs with the same start and data order are nearly identical at step 128 (below 0.05 of unrelated runs’ disagreement). It was 0.054.
- Small models can forecast, token by token, what a larger model will get right (skill at least 0.10 over copying the 160m). It was −0.29 and −0.30, and the forecast’s improvements correlate 0.23 with the actual ones (I had predicted at least 0.3).

## Limits and next experiments

**Limits**

- **Scale.** Models have 1 to 3 layers and widths up to 16. Processes have at most 256 tokens and 32 positions.
- **“Learned first” predicts, but does not explain.** It needs a wide model trained on the same data. The head-start experiments show that order can cause lock-in, but they rest on one slow belief, its twin and one competitor. Without a head start, the starting weights decide which belief wins (Addendum P).
- **Independent beliefs.** Every process is a product of independent parts. Dependent beliefs could share dimensions more cheaply.
- **One family of processes.** In all of them a belief helps the very next token. Processes such as RRXOR, where part of the belief only matters later, are not covered.

**Next, in the order I would run them**

1. **Find out why small models fall short at recalling earlier text.** Beyond their loss level, 31m to 160m lose 0.04–0.08 nats on tokens that need context from beyond the last 64–127 tokens, mostly where a token reappears without the same neighbour. Scoring the 410m model’s matched checkpoints with cut context, and testing loose recall directly, would show whether this comes from attention, the number of heads or the width of the stream.
2. **Train the best narrow read-out of a large language model.** The closed form used here is too weak at low rank to say whether the width of the output layer limits small models; Godey et al. 2024 argue that it does.
3. **Test the sharing rule on real features.** Prediction: sparse-autoencoder features whose directions overlap strongly are on for similarly long stretches of text, after controlling for how often they fire. If features with very different persistence overlap just as often, the rule does not carry over.
4. **Give a hard belief a deliberate head start in a small language model,** by putting it early in the training data. In the toy processes what is learned first gets locked in; Pythia’s runs do not lock in their quirks, so whether a deliberate head start lasts is still open.
5. **Drop independence,** and add beliefs that only pay off later.
6. **Test what sets the pace of turnover.** Train pairs of small models on the same data with different learning-rate schedules, and see whether their differences turn over with steps, with learning rate spent, or with the data seen.
7. **Measure pure numerical instability in language-model training.** Rerun a small model with the same start, data and hardware, and again with one bit of one weight changed, and compare their disagreement with that of unrelated runs.

## The two starting questions

**1. What would convince me that toy results say something about real language models?**

I would want the toy theory to make a quantitative prediction about a language model that a cheaper explanation gets wrong. Finding a belief simplex with a high probe score is not enough. Most of the Mess3 belief is set by the last token, so [one replication](https://github.com/llevadot11/belief-geometry-finite-capacity) gets R² = 0.946 from an untrained network. In Mess3 the next-token distribution is also a linear function of the belief, so a model that encoded only its next prediction would pass too. I would look for natural text whose generator is known (chess transcripts, bracket nesting, calendars), and for contexts that share a next-token distribution but have different futures. The geometry should be written down in advance. It should beat an untrained network, the next-token distribution and an order-k Markov model. Patching it should change predictions several tokens later, in the way Bayes’ rule says.

[Balcells et al. (2026)](https://arxiv.org/pdf/2609.17376) get part of the way: open language models show belief geometry for HMM sequences placed in their prompt, with R² of 0.83 to 0.99 and working interventions. That shows language models can do this, not that they do it for language. The gap I care about most is capacity. The toy networks in these papers had room for the exact answer, and a language model never does. So the result that would persuade me most is about errors: a theory that names which beliefs a model of a given size will fail to hold, checked on toys and then on a size series. If the beliefs it says the small model drops are the ones the larger model regains, toys are informative.

**2. A process whose belief state should not be linearly represented, although prediction is near-optimal**

Random-access memory. The generator repeats blocks: write 16 fair bits, one per token; emit a query q, uniform on 1 to 16; emit bit number q. This is a finite HMM whose hidden state is the phase plus the register contents. After the last write, the belief is a single vertex of a simplex with 65,535 dimensions. A small transformer can predict this almost perfectly: at the query token, one attention head matches q to the position where that bit was written and copies it. But at the last write position I would expect the residual stream, even concatenated over all layers, to hold little beyond its own token and position. The cheap argument is counting, since 65,535 dimensions do not fit. The stronger claim is that even the 16 separate marginals, which would fit easily, are mostly missing. The next token there is a coin flip whatever the bits are, so the loss at that position never asks for them. The later answer can read each bit from where it was written, so copying an old bit forward earns nothing.

The underlying reason is that a belief state is what a recurrent predictor must carry. A transformer keeps its whole past available through attention, so it only has to compress the past into the current position as far as the current prediction needs. Here the belief is spread across positions, not layers, so concatenating layers cannot recover it. The paper’s processes cannot show this difference. In RRXOR, the belief only ever involves the phase, the current bit and the XOR about to be emitted, all of which are needed right there.

**I tested this, and the answer was only partly right.** A 2-layer, 64-wide GPT-2-style model answers at least 99.99% of the queries and comes within 0.05% of the optimal loss. Most of the belief is indeed unreadable at the last write position: with all layers concatenated, the typical bit more than one token old has R² = 0.13. But I had predicted a mean below 0.1, and it was 0.18 and 0.23 in two models, because each keeps one old bit almost fully readable. An untrained copy of the same network gives 0.72 and 0.84. So training does not build this part of the belief; it removes most of what random attention leaks. When the query arrives, the one bit it asks for is readable with R² = 1.00.

My argument had a gap. Copying an old bit forward earns nothing, but it costs nothing either, so some bits get copied. I then guessed that a longer register would dilute this, and that was wrong too: with 48 bits the model had learned only 86% of the answers when training ended, and old bits had a mean R² of 0.25. A cost on carrying information, such as weight decay, is the missing ingredient. I have not tested it.

## Derivations

A context h has the exact next-token distribution p\_h. The final stream is a vector z\_h of d numbers and the logits are U z\_h + b.

**1. The read-out bound.** Whatever the layers compute, the excess loss is at least

```math
L^*(d)\;=\;\min_{U,\,b,\,(z_h)}\;\mathbb{E}_h\,\mathrm{KL}\!\left(p_h\,\middle\|\,\mathrm{softmax}(U z_h+b)\right),\qquad z_h\in\mathbb{R}^d
```

It is zero exactly when the log-probability vectors, taken up to an additive constant, lie in a d-dimensional affine subspace. For independent beliefs with n\_1, n\_2, … values that takes the sum of (n\_k − 1) dimensions, however many joint states there are. Shai et al. (2024) conjecture that minimal loss needs at least as many stream dimensions as the smallest generator has states. As far as the read-out is concerned, eight independent yes/no beliefs are a counterexample: 256 states, 8 dimensions. The width-14 models come within 1% of all the available information.

**2. Why value per dimension.** Suppose the beliefs are weakly predictive. Expanding the KL divergence to second order turns the bound into a weighted low-rank approximation, and the Eckart–Young theorem gives

```math
L^*(d)\;\approx\;\tfrac12\sum_{i>d}\sigma_i^2
```

where the σ are the canonical correlations between past and next token, in decreasing order. Independent beliefs contribute separate σ. A symmetric n-way belief worth v nats contributes n − 1 equal ones:

```math
\sigma^2=\frac{2v}{n-1}
```

Keeping the d largest therefore means keeping beliefs in order of v/(n − 1), their value per dimension. All reported predictions come from solving the bound numerically, without this approximation.

**3. Why bits can give another order.** For Gaussian-like beliefs, a bit budget ranks the same σ in the same order and only makes the cut-off gradual: component i keeps the share 1 − (θ/σ\_i)². The order itself can change for many-way beliefs. One that holds I\_n nats about its n-way category (at most ln n) can be passed on for roughly that many nats, so it returns about v\_n/I\_n per nat on average. A graded 2-way belief returns at most 2v\_2 per nat. Dimensions favour the 2-way belief and bits the n-way one roughly when

```math
\frac{1}{n-1}\;<\;\frac{v_2}{v_n}\;<\;\frac{1}{2 I_n}
```

The 12-way belief used here holds 1.54 nats, so the window runs from 0.09 to 0.32, and the ratio of 0.20 lies inside it. The pair itself was chosen with the exact curves, not with this estimate.

**4. One filter per direction.** In a one-number stream every head of the first layer reads the same number e(x). If attention depends only on distance, the layer returns

```math
z_t=\varphi\!\Big(\sum_{j\ge 0}k_j\,e(x_{t-j})\Big)
```

with one set of weights k for everything that e contains (apart from normalisation near the start of a sequence). The best weights for a belief fall off as θ^j, where θ is the decay of its optimal filter. Two beliefs with different θ cannot both be filtered well. The one-filter limit optimises e, k, φ and the read-out together. A one-layer model with position-only attention cannot exceed it by construction. Attention that also depends on content could, and in the one-layer models it never did.

## Reading list

**Read for this study**

- [Shai et al. 2024](https://arxiv.org/abs/2405.15943): the starting paper. Its section 4.2 holds the two conjectures examined here, on rate–distortion and on the number of stream dimensions.
- [Shai et al. 2026](https://arxiv.org/abs/2602.02385): independent parts get separate subspaces. No model there was narrower than the beliefs it had to hold.
- [Ehrlich et al. 2026](https://arxiv.org/abs/2611.02047v1): the same result for interacting agents, with interventions.
- [Balcells et al. 2026](https://arxiv.org/pdf/2609.17376): belief geometry in open language models prompted with HMM data.
- [llevadot11](https://github.com/llevadot11/belief-geometry-finite-capacity) and [KyleJWright](https://github.com/KyleJWright/squeezing-belief-geometries): the two public width studies this one builds on.
- [Toy transformers may represent belief-state geometry optimally but not minimally](https://www.lesswrong.com/posts/vzav5kfbRCDQyEB8v/toy-transformers-may-represent-belief-state-geometry): transformers keep information they no longer need.

**Read as abstracts or search excerpts only**

- [Piotrowski et al. 2025](https://arxiv.org/abs/2502.01954v1): what one attention layer can do to a belief. The closest relative of the one-filter limit.
- [Marzen and Crutchfield 2017](https://arxiv.org/abs/1702.08565): how nearly optimal predictive features scale. Shai et al. cite it for rate–distortion.
- [Finzi et al. 2026](https://arxiv.org/abs/2601.03220): epiplexity, how much a bounded learner can extract from data.
- [Tishby and Polani 2011](https://link.springer.com/chapter/10.1007/978-1-4419-1452-1_19): the information an agent must keep in order to act well. The publisher’s page would not open for me.
- [Scherlis et al. 2022](https://arxiv.org/abs/2210.01892): toy autoencoders give capacity to features by marginal loss. The same economics as here, without time.
- [Godey et al. 2024](https://arxiv.org/abs/2404.07647): small language models are limited by the width of their output layer. The read-out bound at work in real models.
- [Biderman et al. 2023](https://arxiv.org/abs/2304.01373): Pythia, every size trained on the same data in the same order, with 154 checkpoints each.
- [van der Wal et al. 2025](https://arxiv.org/abs/2503.09543): PolyPythias, nine more seeds for each of the five smallest sizes. The second training runs used here.
- [Xia et al. 2023](https://arxiv.org/abs/2212.09803): OPT models of different sizes improve on similar tokens at the same perplexity. The closest earlier result to the Pythia test.
- [Chang et al. 2023](https://arxiv.org/abs/2308.15419): learning curves of single tokens; frequent tokens are learned earlier and vary less between runs.
- [Summers and Dinneen 2021](https://arxiv.org/abs/2103.04514): in image classifiers every source of run-to-run randomness gives about the same variety, and one changed bit in one starting weight nearly as much as a new seed.
- [Tang et al. 2026](https://arxiv.org/abs/2610.30884), appendix A.4.1: the PolyPythias weight-seed runs restart from the original 160m’s weights and keep its data order.
- [Identically trained language models break on different jailbreaks (2026)](https://arxiv.org/abs/2610.34074): same-seed reruns of 1B models end almost as far apart as different seeds; sharing only the start or only the data order has no detectable effect.
- [Hidden sensitivity in LLM pre-training (2026)](https://arxiv.org/abs/2611.28830): a tiny perturbation of one checkpoint grows during continued training, most at high learning rate, while the loss hardly moves.
