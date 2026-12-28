# Handover: state of the work on 29 Dec 2026, 05:20 IST

Written so that a new agent session can continue without the old conversation. Read this, then `REPORT.md`
(the write-up), then the last few addenda of `PREREG.md` and sections of `OUTCOMES.md`.

## 1. The project in one paragraph

The user's brief: find out which approximations transformers learn when they are too small to hold every belief
about their data, using tractable processes (HMMs) where beliefs are known exactly; propose candidate
approximations from theory, design the experiments, run them, all agent-driven (evaluations, parallel agents,
reviews), with research taste and an AI-safety motivation. It also posed two starting questions about Shai et al.
2024 (arXiv 2405.15943), answered at the end of `REPORT.md`. The study then moved from toy processes (about 2,100
small transformers) to Pythia (does a small model keep what a larger model learned first?) and from there to what
two training runs of one model disagree about.

## 2. The user's standing instructions

- Keep a running list of taste and design decisions that were not in the prompt, with the other options
  considered for each (`DECISIONS.md`, D1 to D71 so far). At the end of each phase, give the user a table of that
  phase's decisions and the alternatives.
- "Don't stop, go next and next till you find something really novel and good insights as a whole, and once you
  get that, go deep and deep." Mentor-like, with research taste; AI-safety motivated.
- Pre-register: write each prediction and pass mark as a dated addendum in `PREREG.md` and commit it before the
  data it predicts is computed. Record every outcome in `OUTCOMES.md`, failures included; label anything found
  after seeing the data as exploratory or post hoc.
- Do not start a new review agent unless the user asks (the user stopped the second one).
- Never ask for a Hugging Face token in chat. Do not route around network policy or the Hugging Face anonymous
  download quota, which was close to used up: download sparingly.
- GitHub: commit as `Samarth Sharma <142962370+samartho4@users.noreply.github.com>`. The repository is private.
  No CI pipeline or other heavy GitHub set-up. `main` is the clean branch; this branch (`agent-workspace`) may
  carry anything needed to keep working.

## 3. Where things are

| What | Where |
| --- | --- |
| Live report (Claude doc) | https://claude.ai/artifact/PQSjMbxdF3Uhknk1tZRZUP (slug b56f0399-eb55-46e1-abe1-bab90e4615d4), rev 94 |
| Same report as markdown | `REPORT.md` (exported 29 Dec 05:00; keep both in step when the report changes) |
| Predictions / outcomes / decisions | `PREREG.md` (addenda A to T), `OUTCOMES.md`, `DECISIONS.md` |
| Reviews and their scripts | `reviews/` |
| Exploratory scripts | `exploratory/` (kept as run; paths are the old machine's) |
| Per-token losses of every scored checkpoint | `results/pythia/loss/<model>/<split>/step<N>.npy` (this branch only) |
| Short-context losses | `results/pythia/loss_window/` |
| Best-code and temperature grids, n-gram counts | `results/pythia/grids.npz`, `counts.npz` (this branch only) |
| Evaluation text (token ids, docs, domains) | `results/pythia/text.npz` (this branch only; on main rebuild with `python pythia/data.py`) |
| Toy per-token losses for Addendum Q | `results/chaos_loss/` (this branch only) |
| Not in git (rebuild) | `results/pythia/feat/` (410m features, 517 MB, `pythia/bestcode.py`); the Pile prefix (`pythia/data.py`, 92 MB) |

Downloads go to `PYTHIA_CACHE` (default `~/.cache/belief-budget`): checkpoints, tokenizer, `pile/val.jsonl.zst`,
`pile/test.jsonl.zst`.

### Editing the live report (Claude Docs tools)

- One tab, `5a5c1103-4a57`; body node `1ed69484-8daf`; block ids start `mzwwm5t306q`.
- Edits: `update` with ref `{"object":"node","id":"1ed69484-8daf"}`, engine `prose`, container
  `{"kind":"project","id":"b56f0399-eb55-46e1-abe1-bab90e4615d4"}`. Replacing a whole block needs `ifHash` and
  `ifRev` from a read or acknowledgement that showed that block whole.
- Figures: `upload_asset`, then `create` a blob (payload `{"asset": <id>}`), then insert a figure block by value.
  One upload was refused once because invited guests outside the user's organisation can open the doc; a retry
  worked.
- Newest section, "What two training runs of the same model disagree about": its paragraphs are, in order, the
  lead `.53981`, bottom line `.54372`, lock-in `.54954`, checkpoint part `.55880`, start/data `.56374`, difficulty
  `.57456`, slump `.57677`, Figure 9 `.71721`, toy contest `.63644`, learning rate `.64806`, closing `.58106`.
  Others: "In short" `.58498`, Checks `.58918`, failed predictions `.35712`, next experiments `.32664`, reading list
  `.21409`, forecasting `.66686`, limits item `.32153`. (Full ids are the prefix plus these suffixes.)

## 4. Definitions and conventions used everywhere

- **Learned first (LF):** the 410m checkpoint (interpolated between neighbours) whose mean loss equals the small
  model's; its per-token losses are the prediction.
- **Persistence:** correlation over tokens between the run-to-run per-token difference at step t and at the end.
- **Disagreement:** half the variance of the per-token loss difference between two runs, means removed.
  **Ratio:** a pair's disagreement over that of unrelated runs at the same step. **Lasting share of the start:**
  1 − (same-start disagreement)/(other-start disagreement).
- **Robustness defaults:** losses capped at 20 nats; document 37 (a machine-generated JSON page, 11% of the test
  text) left out; token mask `D["m"]` = gains above 1 nat in both 410m runs; leave-one-run-out ranges; 300
  document-bootstrap resamples.
- **Runs:** original Pythia 14m/31m/70m/160m/410m (checkpoints every 1,000 steps plus early log-spaced ones);
  PolyPythias `-seed1`…`-seed9` (other start and data order); 160m `data-seed1..3` (same start as the original,
  checked by weight hashes in `pythia/startcheck.py`, other data order); 160m `weight-seed1..3` (same start AND the
  original's data order; Tang et al. 2026, confirmed by co-movement of per-token changes, 0.16–0.19 against
  0.01–0.03).
- **Toy trainer** (`beliefbudget/ctrain.c` / `ctrain.py`): deterministic, bit-identical replays; start
  `mod.init(10000+seed)`, data RNG `SeedSequence([seed, 987])`; Adam (0.9, 0.98), clipping, linear warm-up, then
  cosine to `lr_end` (a fraction of `lr`): `a = st<warmup ? lr*(st+1)/warmup :
  lr*(lr_end+(1-lr_end)*0.5*(1+cos(pi*(st-warmup)/(total-warmup))))`, so `lr_end=1, warmup=0` is a constant rate.
  `Opt` (frozen dataclass): steps 5000, B 64, lr 5e-3, lr_end 0.02, warmup 100, clip 1.0. `Model`: V, d, L=2, H=4,
  dh=4, m=64, T=32, abspos, ln, channel, decm, rk, noqk; 16 float lanes (AVX-512). External data:
  `Trainer(mod, opt, None, seed, 1.0, data=rows)` (the 1.0 is the noise `snr`, unused here) with rows of shape (n, T+1), first column the BOS id.

## 5. Where the results stand

All addenda A to T are run, scored and reviewed; `OUTCOMES.md` has every number. In Addenda I to T, 36 frozen
predictions: 21 passed, 2 held for some models only, 13 failed. The current bottom line (capped, document 37 out):

| Model | On the 410m path | Systematic departure | Run noise | Early share |
| --- | --- | --- | --- | --- |
| 14m | 0.736 | 0.084 | 0.180 | 0.90 |
| 31m | 0.694 | 0.065 | 0.241 | 0.91 |
| 70m | 0.594 | 0.072 | 0.334 | 0.89 |
| 160m | 0.377 | 0.072 | 0.551 | 0.84 |

Main threads, newest last:

- A run's per-token quirks are not fixed early (persistence 0.02–0.06 at step 4,000; 0.11–0.17 at 16k; 0.19–0.27
  at 32k; 0.33–0.45 at 64k). Sizes move together until 32k.
- Sharing start and data order barely matters by the end: same start, other order 0.96 of unrelated runs'
  disagreement; same start and order 0.96 (0.05 at step 128, 0.52 at 2k, 0.82 at 64k). Second pairs agree within
  0.05.
- The pace of turnover follows plain steps better than the learning rate actually applied (that clock fits about
  three times worse), but the Pythia data cannot separate steps from learning-rate time (per-model normalisation).
- Toy contest (Addendum P): with no head start the starting weights decide which belief survives (other data 1.00
  agreement, one flipped bit 1.00, other start 0.42–0.71), settled by step 250. Toy learning-rate grid (Q): one-bit
  twin's ratio rises with the rate (wide model 0.010 → 0.38 at 8× the default), still short of Pythia.
- Forecasting a larger model from small ones (R) failed on size, not direction (skill −0.29; correlation 0.23).

## 6. What was in progress: what sets the pace of turnover (planned Addendum U)

The user's last research instruction ("ok do that") was to train small language models on the same data with
different learning-rate schedules, to find what sets the pace at which run-specific quirks are rewritten: steps,
learning-rate-weighted time, or the absolute rate. Nothing has been frozen or run yet.

Done: `python experiments/lrclock_prep.py` writes byte-level text from the cached Pile prefix
(`results/lrclock/train_bytes.npy`, 96 MB from 17,571 validation documents; `test_bytes.npy`, 2 MB from 356 test
documents). A timing run of the C trainer on this text (V=256, T=64; d=64/96/128 with dh=d/4, m=4d) was stopped
before it reported; time it first. A PyTorch tiny model was estimated at 0.3–1 s per step, too slow.

Plan, to refine before freezing:

1. Rows of shape (n, 65) from the bytes, BOS first; a model around d=64–128, L=2, T=64.
2. Schedules: (a) constant η0; (b) cosine to 10% (Pythia-like); (c) constant η0/4; (d) η0 then η0/10 at the
   midpoint. Arbitrary schedules: run in chunks (e.g. 50 steps) with `lr_end=1, warmup=0`, a new `Opt` per chunk
   (it is frozen) or replace `tr.opt`.
3. Three seeds per schedule (pairs differ in start and data order); per-token held-out losses at log-spaced
   checkpoints; persistence corr(D(t), D(T)) per schedule, and the same ratios as for Pythia.
4. Predictions to freeze as Addendum U, e.g.: a steps clock gives the same persistence curve for every schedule; a
   learning-rate-time clock gives a plateau once the rate decays and slower turnover at η0/4. Watch the confound
   that a low rate also slows loss progress.
5. Then: outcomes, decision rows (D72 onwards), report section (the next-experiments item "Test what sets the pace
   of turnover" becomes a result), and a decisions table for the user.

Other next experiments, in the report's order: why small models fall short at recalling earlier text; a trained
narrow read-out of a large model; the sharing rule on sparse-autoencoder features; a deliberate head start in a
small language model; dependent beliefs; pure numerical instability (same start, data and hardware, one bit
changed).

## 7. Environment notes from the first session

- The cloud workspace allows package registries and Hugging Face; other sites may be refused. Pythia checkpoints
  are read with plain downloads (`HF_HUB_DISABLE_XET=1` is set in `pythia/common.py`); occasional 429s need a retry.
- GitHub: this session's access was scoped to attached repositories. Creating a repository needed the web page
  (Claude in Chrome); pushing needed the repository attached with push access.
- `python -m pytest -q tests` (28 tests, about 25 s) must pass before a commit; the C tests need AVX-512.
- To restart in a new chat, a good first message: "Attach samartho4/belief-budget, check out the agent-workspace
  branch, read CLAUDE.md and HANDOVER.md, and continue from section 6."
