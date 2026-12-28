"""Held-out Pile text for the Pythia test, packed the way Pythia was trained (documents joined by <|endoftext|>).

    python pythia/data.py            # builds results/pythia/text.npz, counts.npz, text_meta.json

Sets (none overlap): `check` and `fit` and the count corpus come from the validation file, in that order;
`test` comes from the start of the test file.
"""
import io
import json
import sys

import httpx
import numpy as np
import zstandard
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from tokenizers import Tokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import CACHE, COUNT_TOKENS, EOS, RES, SEQ_LEN, SETS, VOCAB, repo  # noqa: E402

# Candidate copies of the Pile's held-out splits on Hugging Face, in order of preference.
CANDIDATES = [
    ("monology/pile-uncopyrighted", {"val": "val.jsonl.zst", "test": "test.jsonl.zst"}),
]
PREFIX_BYTES = {"val": 80 << 20, "test": 8 << 20}


def tokenizer():
    return Tokenizer.from_file(hf_hub_download(repo("pythia-70m"), "tokenizer.json", cache_dir=str(CACHE / "tok")))


def locate():
    api = HfApi()
    for ds, files in CANDIDATES:
        try:
            have = set(api.list_repo_files(ds, repo_type="dataset"))
        except Exception as e:  # noqa: BLE001
            print("not available:", ds, type(e).__name__)
            continue
        ok = {k: (v if v in have else next((f for f in have if f.endswith(v)), None)) for k, v in files.items()}
        if all(ok.values()):
            return ds, ok
        print("files missing in", ds, ok)
    raise SystemExit("no copy of the Pile validation/test split found")


def download_prefix(ds, fname, nbytes):
    """First `nbytes` of a .jsonl.zst file (the rest is never needed)."""
    out = CACHE / "pile" / fname.replace("/", "_")
    if out.exists() and out.stat().st_size >= min(nbytes, 1):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    url = hf_hub_url(ds, fname, repo_type="dataset")
    with httpx.stream("GET", url, headers={"Range": f"bytes=0-{nbytes - 1}"}, follow_redirects=True,
                      timeout=httpx.Timeout(60.0, read=300.0)) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            got = 0
            for chunk in r.iter_raw(1 << 20):
                f.write(chunk)
                got += len(chunk)
                if got >= nbytes:
                    break
    return out


def docs(path):
    """Documents from a (possibly truncated) .jsonl.zst file; the last, cut-off line is dropped."""
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
        buf = b""
        while True:
            try:
                chunk = reader.read(1 << 20)
            except zstandard.ZstdError:
                return
            if not chunk:
                return
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for ln in lines:
                if ln.strip():
                    yield json.loads(ln)


def pack(it, n_seq, tok, domains):
    """Join documents with <|endoftext|> and cut into n_seq rows of SEQ_LEN tokens."""
    need = n_seq * SEQ_LEN
    ids, dom, doc = [], [], []
    k = 0
    for d in it:
        t = tok.encode(d["text"]).ids + [EOS]
        name = d.get("meta", {}).get("pile_set_name", "unknown")
        if name not in domains:
            domains.append(name)
        ids += t
        dom += [domains.index(name)] * len(t)
        doc += [k] * len(t)
        k += 1
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise SystemExit("not enough text")
    shape = (n_seq, SEQ_LEN)
    return (np.array(ids[:need], np.int32).reshape(shape), np.array(dom[:need], np.int16).reshape(shape),
            np.array(doc[:need], np.int32).reshape(shape), k)


def counts(it, tok, n_tokens):
    uni = np.zeros(VOCAB, np.int64)
    keys, total, ndocs, batch = [], 0, 0, []

    def flush(batch):
        nonlocal total
        enc = tok.encode_batch([d["text"] for d in batch])
        seq = np.concatenate([np.array(e.ids + [EOS], np.int64) for e in enc])
        uni[:] += np.bincount(seq, minlength=VOCAB)
        keys.append(seq[:-1] * VOCAB + seq[1:])
        total += len(seq)

    for d in it:
        batch.append(d)
        ndocs += 1
        if len(batch) == 2000:
            flush(batch)
            batch = []
            if total >= n_tokens:
                break
    if batch and total < n_tokens:
        flush(batch)
    k, c = np.unique(np.concatenate(keys), return_counts=True)
    return uni, k, c.astype(np.int32), total, ndocs


def main():
    RES.mkdir(parents=True, exist_ok=True)
    ds, files = locate()
    print("dataset", ds, files)
    tok = tokenizer()
    domains = []
    out, meta = {}, {"dataset": ds, "files": files, "seq_len": SEQ_LEN}
    val = docs(download_prefix(ds, files["val"], PREFIX_BYTES["val"]))
    for name in ["check", "fit"]:
        t, dm, dc, nd = pack(val, SETS[name], tok, domains)
        out[f"{name}_tokens"], out[f"{name}_domain"], out[f"{name}_doc"] = t, dm, dc
        meta[f"{name}_docs"] = nd
    uni, bk, bc, total, nd = counts(val, tok, COUNT_TOKENS)
    meta.update(count_tokens=int(total), count_docs=nd)
    test = docs(download_prefix(ds, files["test"], PREFIX_BYTES["test"]))
    t, dm, dc, nd = pack(test, SETS["test"], tok, domains)
    out["test_tokens"], out["test_domain"], out["test_doc"] = t, dm, dc
    meta["test_docs"] = nd
    meta["domains"] = domains
    np.savez_compressed(RES / "text.npz", **out)
    np.savez_compressed(RES / "counts.npz", unigram=uni, bigram_keys=bk, bigram_counts=bc)
    (RES / "text_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
