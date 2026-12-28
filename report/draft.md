# What a transformer gives up when it cannot hold every belief  (draft for review; numbers marked ? are pending)

## Claims
C1. On random products of plain beliefs, narrow transformers keep beliefs in the order predicted by the best d-number
    code (loss per dimension); rate-distortion, belief variance, total value and learning order do clearly worse. (pending ?)
C2. On a 2-way + 12-way process, narrow models keep the 2-way belief first (width 1: 0.99 / 0.00 in 4 of 5 models). Best
    d-number code error 0.07, rate-distortion 0.46. With a noisy 16-wide stream, rate-distortion error is 0.14 (pass mark 0.12
    missed); the best one-position code for that channel matches at signal-to-noise >= 8 only.
C3. Two equally valuable beliefs share a one-number stream only when their memory lengths match. At a 12-fold difference the
    weaker one is gone (<= 0.02) in 7 of 8 models. Same models with 8 numbers in the stream but a rank-1 read-out share at every
    memory difference. Interpretation: an attention head filters a direction, not the beliefs in it. Support: 0 of 40 one-layer
    models exceed the computed one-filter limit by > 0.005, 10 of 72 two-layer and 10 of 40 three-layer models do; with four beliefs in
    two dimensions, slow pairs with slow and fast with fast in 7 of 7 models that keep all four (predicted beforehand), and none of
    16 equal-memory controls splits into two clean pairs; a dropped belief's symbol has <= 0.14% of the embedding variance (19 of 19).
C4. One dimension, slow vs fast belief. Easy/easy: share of models keeping the slow one goes 0% -> 100% between value ratios 1/2 and 2.
    Hard slow belief: 17% -> 42% over the same range, 58% at ratio 5. Head start of 2,000 steps for the fast belief: 0 of 36 models ever
    switch to the hard one (ratios 1.2, 2, 3); head start for the hard one: 36 of 36 keep it. Retained information at ratio 3: 0.25 vs 0.67.
    40,000 steps change nothing in 8 of 8. At width 8 the hard belief is learned within 300 steps.
    With two easy beliefs and a third worth twice either: easy third kept at width 1 in 8 of 8; hard third in 0 of 16 at width 1,
    6 of 16 at width 2, 16 of 16 at width 3.
C5. Probing: 93 dropped beliefs in the eight-belief models have all-layer R2 <= 0.05. In 23 sharing width-1 models, probes for the true
    beliefs give R2 ~ 0.49 (final stream) and a probe for the predicted mixture 0.99 (minimum 0.97).
C6. Eight binary beliefs (256 joint states): each added dimension adds one belief in order of value; width 14 retains 99% of
    the information, width 8 90%. From width 6 on, one belief fewer is held than dimensions allow.

## Mathematical notes in the report
N1. Read-out bound: for logits U r + b with r in R^d, excess loss >= min over (U, b, z_h) of E_h KL(p_h || softmax(U z_h + b)).
N2. Weak-signal limit: the bound becomes 1/2 * sum_{i>d} sigma_i^2, sigma_i = canonical correlations between past and next token. An
    n-way belief worth v nats contributes n-1 equal terms with sigma^2 = 2v/(n-1), so order = value per dimension.
N3. Bits: an almost certain n-way belief returns v/ln n nats of prediction per nat of rate at every budget; a graded 2-way belief returns at
    most sigma^2 = 2v per nat, falling as it fills. The two orders disagree when 1/(n-1) < v_2/v_n < 1/(2 ln n).
N4. A width-1 stream after one attention layer with position-only attention is g(e(x_t), sum_j k_j e(x_{t-j})): one kernel k for everything in it.

## Data and code
Repository: /home/claude/belief-budget  (PREREG.md, experiments/, beliefbudget/, results/)
