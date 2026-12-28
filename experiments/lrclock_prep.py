"""Byte-level training and held-out text for the learning-rate-schedule experiment (planned Addendum U).

Reads the cached Pile prefix that pythia/data.py downloads (PYTHIA_CACHE/pile/{val,test}.jsonl.zst) and writes
results/lrclock/train_bytes.npy (96 MB) and test_bytes.npy (2 MB). These files are not committed; rerun this.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pythia"))
from common import CACHE, ROOT  # noqa: E402

OUT = ROOT / "results" / "lrclock"


def read_bytes(path, limit):
    out, n_docs = bytearray(), 0
    with open(path, "rb") as f:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True),
                                encoding="utf-8", errors="ignore")
        try:
            for line in text:
                try:
                    t = json.loads(line).get("text", "")
                except ValueError:
                    continue          # the prefix ends mid-line
                if t:
                    out += t.encode("utf-8", errors="ignore") + b"\n\n"
                    n_docs += 1
                    if len(out) >= limit:
                        break
        except zstandard.ZstdError:
            pass                      # truncated frame at the end of the prefix
    return np.frombuffer(bytes(out[:limit]), np.uint8), n_docs


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    train, nd = read_bytes(CACHE / "pile" / "val.jsonl.zst", 96_000_000)
    test, nt = read_bytes(CACHE / "pile" / "test.jsonl.zst", 2_000_000)
    np.save(OUT / "train_bytes.npy", train)
    np.save(OUT / "test_bytes.npy", test)
    print(f"train {len(train):,} bytes from {nd} documents; test {len(test):,} bytes from {nt} documents")
