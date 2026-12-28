# The Pythia test

Does a capacity-limited language model keep what a larger model learns first? The predictions and pass
marks are in `../PREREG.md` (Addendum F, frozen before any Pythia data was downloaded); the reasons for each
choice are in `../DECISIONS.md` (D25 onwards).

## Running it

Needs network access to `huggingface.co` and `*.hf.co` (checkpoints and the Pile's held-out text), about
3 GB of free disk at a time, and about two hours on two CPU cores.

    pip install torch transformers safetensors tokenizers huggingface_hub zstandard
    python pythia/run_all.py                # everything; safe to rerun, finished pieces are skipped
    python pythia/run_all.py --only main    # stop after the main comparison
    python -m pytest tests/test_pythia_rules.py

Progress goes to `results/pythia/log.txt`; the scored outcome of every prediction to
`results/pythia/outcomes.json` (`checks`); figures to `figures/pythia_*.png`.

## Files

- `common.py`: models, checkpoint grids, text sizes, paths.
- `data.py`: the Pile validation and test text, packed with `<|endoftext|>` as in training; unigram and
  bigram counts.
- `score.py`: per-token losses of any checkpoint (`run`), extra checkpoints around each matched point
  (`refine`), which independent runs exist (`discover`), and the float32 check (`precision`).
- `bestcode.py`: losses of the reference's best rank-k read-out and of the reference at higher temperatures.
- `rules.py`: the seven rules, each matched to the small model's mean loss.
- `analyse.py`: scores, bootstrap intervals, the binned tests (F2, F5, F6) and pass/fail for F1-F6.
- `figures.py`: the two figures.
- `run_all.py`: everything above, in order.

## What small models give up (Addendum H)

    python pythia/score.py window pythia-410m test 143000 --mode lin16   # context cut to 64-127 tokens
    python pythia/score.py window pythia-14m test 143000 --mode fp32
    python pythia/phase3.py                                               # -> results/pythia/outcomes_h.json

- `tokens.py`: the seven kinds of token (copy, number, word piece, name, function word, other word, symbol).
- `phase3.py`: composition of late-learned tokens, residuals from learned first and late-training drift by
  kind, with document resampling; Figure 8 (`figures/pythia_kinds.png`). Checks added after the frozen run
  (independent 410m reference) are labelled in the code.
