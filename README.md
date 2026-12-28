# belief-budget

What does a transformer give up when it cannot hold every belief about its data-generating process?

Small transformers are trained on products of independent switching processes in which each belief has a
separately adjustable value, number of read-out dimensions, number of bits, memory length and
computational difficulty. Every theory of what should be kept is computed from the process alone and
compared with what the trained models keep.

## Layout

| Path | What it is |
| --- | --- |
| `PREREG.md` | Hypotheses and pass marks, committed before the main runs, with five dated addenda |
| `OUTCOMES.md` | What happened to every prediction, including the ones that failed |
| `DECISIONS.md` | Running log of design decisions and the alternatives considered |
| `beliefbudget/process.py` | The processes and their exact Bayesian filters |
| `beliefbudget/theory.py` | Ideal predictors for scarce dimensions, scarce bits, and one filter per direction |
| `beliefbudget/ctrain.c`, `ctrain.py` | Transformer trainer in C with hand-written gradients, and its Python side |
| `beliefbudget/model.py`, `train.py` | The same model in JAX, used to check the C gradients |
| `experiments/spec.py` | Every process and condition, defined once |
| `experiments/make_predictions.py` | Writes `results/predictions.json` (run before training) |
| `experiments/run.py` | All training runs: `python experiments/run.py plain share contest ...` |
| `experiments/score.py` | The comparison of theories |
| `experiments/probe.py`, `grouping.py`, `one_filter.py`, `channel_optimum.py`, `register.py` | The remaining analyses |
| `experiments/figures.py` | Every figure, from `results/` only |
| `replication/` | Independent re-implementation, written from a spec by an agent that did not see this code |
| `results/` | Per-run results (`runs_*.jsonl`), predictions and analysis outputs |

## Reproduce

```bash
pip install -e .                      # needs gcc and a CPU with AVX-512
python -m pytest -q tests             # exact filters vs brute force, C gradients vs JAX autodiff
python experiments/make_predictions.py
python experiments/run.py plain plain_wide        # about 40 minutes on two cores
python experiments/score.py
```

All runs together take about four hours on two CPU cores. Weights are saved only for the experiments
that are probed afterwards (`results/params/`). The commit history shows which predictions were written
before which runs.

## The Pythia test (second phase)

`pythia/` scores Pythia checkpoints on held-out Pile text and compares rules for what a small language model
keeps (Addenda F and G in `PREREG.md`, results in `OUTCOMES.md`). `python pythia/run_all.py` runs everything
(about four hours on two CPU cores, needs access to huggingface.co); `pythia/README.md` has the details.
Per-token losses, the best-code and temperature grids and the n-gram counts (`results/pythia/loss/`,
`grids.npz`, `counts.npz`, about 70 MB) are not in the git history; they come with the archive and let
`python pythia/analyse.py` and `python pythia/figures.py` run without downloading anything.
