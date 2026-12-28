"""Held-out Pile text for the Pythia test, packed the way Pythia was trained (documents joined by <|endoftext|>).

    python pythia/data.py            # builds results/pythia/text.npz, counts.npz, text_meta.json

Sets (none overlap): `check` and `fit` and the count corpus come from the validation file, in that order;
`test` comes from the start of the test file.
"""
import io
import json
import sys

import requests
import numpy as np
import zstandard
from huggingface_hub import hf_hub_download, hf_hub_url
from tokenizers import Tokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import ROOT, CACHE, COUNT_TOKENS, EOS, RES, SEQ_LEN, SETS, VOCAB, repo  # noqa: E402

# Candidate copies of the Pile's held-out splits on Hugging Face, in order of preference.
CANDIDATES = [
    ("monology/pile-uncopyrighted", {"val": "val.jsonl.zst", "test": "test.jsonl.zst"}),
]
PREFIX_BYTES = {"val": 80 << 20, "test": 8 << 20}


def tokenizer():
    return Tokenizer.from_file(hf_hub_download(repo("pythia-70m"), "tokenizer.json", cache_dir=str(CACHE / "tok")))


def locate():
    """Find the held-out files by plain file requests (no Hub API call)."""
    names = {"val": ["val.jsonl.zst", "val/val.jsonl.zst"], "test": ["test.jsonl.zst", "test/test.jsonl.zst"]}
    for ds, _ in CANDIDATES:
        ok = {}
        for k, cands in names.items():
            for f in cands:
                r = requests.head(hf_hub_url(ds, f, repo_type="dataset"), allow_redirects=False, timeout=60)
                print("  probe", ds, f, r.status_code, flush=True)
                if r.status_code in (200, 302, 307):
                    ok[k] = f
                    break
        if len(ok) == len(names):
            return ds, ok
    raise SystemExit("no copy of the Pile validation/test split found")


def download_prefix(ds, fname, nbytes):
    """First `nbytes` of a .jsonl.zst file (the rest is never needed)."""
    out = CACHE / "pile" / fname.replace("/", "_")
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    url = hf_hub_url(ds, fname, repo_type="dataset")
    with requests.get(url, headers={"Range": f"bytes=0-{nbytes - 1}"}, stream=True, timeout=(60, 300)) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            got = 0
            for chunk in r.raw.stream(1 << 20, decode_content=False):
                f.write(chunk)
                got += len(chunk)
                if got >= nbytes:
                    break
    tmp.rename(out)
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


def save_npz(path, **arrays):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)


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
    # Written to temporary names first, so an interrupted run never leaves a partial file under the real name.
    save_npz(RES / "text.npz", **out)
    save_npz(RES / "counts.npz", unigram=uni, bigram_keys=bk, bigram_counts=bc)
    tmp = RES / "text_meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.rename(RES / "text_meta.json")
    print(json.dumps(meta, indent=1))
    check_text(out)


def check_text(out):
    """Compare the rebuilt text with the study's (results/pythia/text.npz is not in the repository; see README)."""
    import hashlib
    ref = ROOT / "results" / "pythia" / "text_sha256.json"
    if not ref.exists():
        return
    want = json.loads(ref.read_text())
    got = {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in out.items()}
    bad = sorted(k for k in want if got.get(k) != want[k])
    print("evaluation text identical to the study's" if not bad else f"WARNING: rebuilt text differs from the study's in {bad}")


if __name__ == "__main__":
    main()
