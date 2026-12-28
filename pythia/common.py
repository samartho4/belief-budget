"""Shared settings for the Pythia test (PREREG.md, Addendum F)."""
import json
import os
from pathlib import Path

# The Xet download path asks the Hub's API for a token per file, and that API is rate-limited from this network;
# plain downloads (resolve -> CDN) are not.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("PYTHIA_RES", ROOT / "results" / "pythia"))
FIG = Path(os.environ.get("PYTHIA_FIG", ROOT / "figures"))
# Downloads (checkpoints, tokenizer, the Pile prefix) go here; set PYTHIA_CACHE to use another folder.
CACHE = Path(os.environ.get("PYTHIA_CACHE", Path.home() / ".cache" / "belief-budget"))

ORG = "EleutherAI"
SEQ_LEN = 1024                       # tokens per packed sequence (1,023 predictions each)
SETS = {"test": 96, "fit": 64, "check": 8}   # sequences per text set
COUNT_TOKENS = 30_000_000            # validation tokens used for unigram and bigram counts
VOCAB = 50304                        # rows of the Pythia embedding matrices
EOS = 0                              # <|endoftext|>, also the document separator in training

WIDTH = {"pythia-14m": 128, "pythia-31m": 256, "pythia-70m": 512, "pythia-160m": 768,
         "pythia-410m": 1024, "pythia-1b": 2048}
LAYERS = {"pythia-14m": 6, "pythia-31m": 6, "pythia-70m": 6, "pythia-160m": 12, "pythia-410m": 24, "pythia-1b": 16}
TEST_MODELS = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m"]
REF = "pythia-410m"
FINAL = 143000

# Reference trajectory: log-spaced, refined later around each test model's matched point.
REF_GRID = [64, 128, 256, 512, 1000, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 13000, 16000, 20000,
            25000, 32000, 40000, 50000, 64000, 80000, 100000, 120000, 143000]
COARSE_GRID = [512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]
OWN_GRID = [128, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 100000, 143000]


def available_steps():
    return [0] + [2 ** i for i in range(10)] + list(range(1000, FINAL + 1, 1000))


def repo(name):
    return f"{ORG}/{name}"


def loss_path(name, split, step):
    return RES / "loss" / name / split / f"step{step}.npy"


def feat_path(name, split, step):
    return RES / "feat" / f"{name}_{split}_step{step}.npy"


def unembed_path(name, step):
    return RES / "feat" / f"{name}_unembed_step{step}.npy"


def scored_steps(name, split):
    d = RES / "loss" / name / split
    if not d.exists():
        return []
    return sorted(int(p.stem[4:]) for p in d.glob("step*.npy"))


def runs():
    """Independent training runs, written by `python pythia/score.py discover`."""
    p = RES / "runs.json"
    return json.loads(p.read_text()) if p.exists() else {}


def window_path(name, split, step):
    """Short-context losses of one checkpoint (score.py --window)."""
    return RES / "loss_window" / name / split / f"step{step}.npy"
