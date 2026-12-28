# belief-budget

**What does a transformer give up when it cannot hold every belief about its data?**

Transformers trained on hidden Markov processes carry the Bayesian belief about the hidden state in their
residual stream ([Shai et al. 2024](https://arxiv.org/abs/2405.15943)), but every model studied so far had room to
spare. Real language models never do. This project asks which beliefs a too-small transformer keeps, which it
drops, and why, using processes where the candidate explanations disagree. Every theory is computed from the
process alone, and every prediction was committed to git before the data it predicts existed.

The evidence: about 2,100 small transformers trained on synthetic processes whose beliefs are known exactly, then
ten Pythia training runs (five sizes, two seeds each) scored on 98,208 held-out tokens.

**The full write-up is [`REPORT.md`](REPORT.md).**

![Retention of eight beliefs by stream width: transformers and the best d-number code form a sharp staircase, rate-distortion a gradual one](figures/staircase.png)

## Findings

1. **A narrow transformer keeps what a wide one learns first, and drops the rest completely.** Across 40 random
   processes this rule predicts what is kept with a mean error of about 0.1 (on a 0 to 1 scale). Rate–distortion
   theory, which counts bits, is the wrong tool: a narrow model is short of dimensions, not bits.
2. **A belief that is hard to compute can lose its place whatever it is worth.** A one-number model that learned
   an easy belief first never gives it up for a hard one worth three times as much: it keeps 25% of the available
   information where 67% is possible.
3. **Two beliefs can share one dimension only if they forget at similar speeds and are learned together**,
   because an attention head averages everything written in one direction with a single filter over the past.
4. **The rule carries over to small language models.** Pythia-410m, at the step where its mean loss equals a
   small model's, predicts the small model's loss on each held-out token at least five times better than any rule
   for sharing out capacity. For Pythia-14m it does as well as a second training run of the 14m itself.
5. **What small language models lose is what larger ones learn late**: names, other content words and context
   from far back. Beyond that, the 31m to 160m models fall short at recalling earlier text (0.04–0.08 nats).
6. **What two runs of one model disagree about is made by training, not by the recipe.** Runs that share their
   starting weights and their data order end up disagreeing about single tokens 96% as much as unrelated runs, and
   a run's quirks keep being rewritten until the end. In a toy contest the opposite holds: the starting weights
   decide which belief survives within the first few hundred steps.
7. **For probing:** a dropped belief is gone, not hidden, and a belief that looks half-present can be a mixture
   that is fully present.

Why this matters for safety: probes and monitors assume that the concept they look for is represented. Models
short of capacity drop and mix beliefs in ways that can be predicted in advance, and much of what distinguishes
one training run from another is not set by its recipe.

## How it was done

| File | What it holds |
| --- | --- |
| [`REPORT.md`](REPORT.md) | The write-up: set-up, results, checks, failed predictions, limits, derivations, reading list |
| [`PREREG.md`](PREREG.md) | Hypotheses and pass marks, frozen before the main runs, with dated addenda A to T |
| [`OUTCOMES.md`](OUTCOMES.md) | What happened to every prediction, including the many that failed |
| [`DECISIONS.md`](DECISIONS.md) | Every design decision that was not in the brief, with the alternatives considered |
| [`replication/`](replication/) | An independent re-implementation, written from a spec by an agent that never saw this code |
| [`reviews/`](reviews/) | Two adversarial reviews that recomputed the numbers with their own code |
| [`exploratory/`](exploratory/) | Exploratory scripts, kept as run |

The commit history shows which predictions were written before which runs. The experiments, code and text were
produced by Claude (Anthropic), working as an autonomous research agent on Samarth Sharma's brief.

## Running it

Python 3.10 or later. The toy trainer (`beliefbudget/ctrain.c`, hand-written gradients) needs gcc and an x86-64
CPU with AVX-512; on other machines its tests are skipped. `requirements.txt` pins the versions used.

```bash
pip install -e .                       # toy experiments: numpy, scipy, matplotlib, jax, optax
python -m pytest -q tests              # exact filters vs brute force, C gradients vs JAX autodiff

python experiments/make_predictions.py # theory predictions, written before any training
python experiments/run.py plain plain_wide   # about 40 minutes on two cores; all runs take about four hours
python experiments/score.py
python experiments/figures.py
```

The Pythia part needs `pip install -e ".[pythia]"` and access to huggingface.co:

```bash
python pythia/data.py                  # held-out Pile text (monology/pile-uncopyrighted), checked against
                                       # results/pythia/text_sha256.json
python pythia/run_all.py               # scores the checkpoints and runs the main comparison
python pythia/score.py run <model> test <steps...> [--window]   # more checkpoints
```

[`pythia/README.md`](pythia/README.md) lists every script and the addendum it belongs to. The per-token losses
behind the later analyses (about 130 MB with the other intermediate data) are on the `agent-workspace` branch,
not on `main`.

## Layout

| Path | What it is |
| --- | --- |
| `beliefbudget/process.py` | The processes and their exact Bayesian filters |
| `beliefbudget/theory.py` | Ideal predictors for scarce dimensions, scarce bits, and one filter per direction |
| `beliefbudget/ctrain.c`, `ctrain.py` | Transformer trainer in C with hand-written gradients, and its Python side |
| `beliefbudget/model.py`, `train.py` | The same model in JAX, used to check the C gradients |
| `experiments/` | Process definitions (`spec.py`), training runs, scoring, probes and figures |
| `pythia/` | Scoring Pythia checkpoints and every analysis of them (Addenda F to T) |
| `results/` | Per-run results, predictions and analysis outputs |
| `figures/` | Every figure in the report |

## Open questions

The report's last section lists the next experiments in order. The most direct ones: why small language models
fall short at recalling earlier text; whether a trained narrow read-out of a large model explains small models;
whether sparse-autoencoder features that share directions persist for similar lengths of text; and what sets the
pace at which a training run's quirks are rewritten (steps, learning rate spent, or data seen).

## Licence and citation

Code: MIT ([`LICENSE`](LICENSE)). Text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
To cite, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).
