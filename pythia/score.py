"""Per-token losses of Pythia checkpoints on the packed text sets.

    python pythia/score.py discover                       # which runs and checkpoints exist -> results/pythia/runs.json
    python pythia/score.py run MODEL SPLIT STEP [STEP ...] [--feat] [--fp32]
    python pythia/score.py refine MODEL SPLIT --targets T1 T2 ...   # add checkpoints until each target is bracketed

Each checkpoint is downloaded into its own folder, scored, and deleted; the next one downloads while the
current one is scored. Results: results/pythia/loss/MODEL/SPLIT/stepN.npy, float32, shape (sequences, 1023):
loss in nats of token t+1 given tokens 0..t.

Everything runs in float32, except that the 410m reference runs use mode 'lin16' (bfloat16 in the linear
layers only) where a check against float32 on separate text passes (Addendum G).
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CACHE, FINAL, RES, available_steps, feat_path, loss_path, repo, scored_steps,  # noqa: E402
                    unembed_path)

torch.set_num_threads(2)


def text(split):
    return np.load(RES / "text.npz")[f"{split}_tokens"]


def _missing():
    from huggingface_hub.errors import (EntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError,
                                        RevisionNotFoundError)
    return (EntryNotFoundError, RemoteEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError)


def _get(name, rev, fname, d, tries=6):
    """One file from a repo revision, by plain file request (no Hub API call), with retries."""
    from huggingface_hub import hf_hub_download
    for attempt in range(tries):
        try:
            return hf_hub_download(repo(name), fname, revision=rev, local_dir=str(d))
        except _missing():
            raise
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            wait = 30 * (attempt + 1)
            print(f"  retry {name} {rev} {fname} in {wait}s: {type(e).__name__} {str(e)[:160]}", flush=True)
            time.sleep(wait)


def fetch(name, step):
    d = CACHE / "ckpt" / f"{name}_step{step}"
    if (d / "done").exists():
        return d
    rev = f"step{step}"
    # Every checkpoint of a run has the same config.json: fetch it once per run (halves the requests per checkpoint).
    cfg = CACHE / "config" / f"{name}.json"
    if not cfg.exists():
        got = _get(name, rev, "config.json", CACHE / "config" / f"{name}_{rev}")
        cfg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(got, cfg)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg, d / "config.json")
    # The original float16 release files exist for every run; the later safetensors conversions are float32 in
    # some repos and missing in others, so the originals are used throughout (Addendum G).
    try:
        _get(name, rev, "pytorch_model.bin", d)
    except _missing():
        _get(name, rev, "model.safetensors", d)
    (d / "done").touch()
    return d


def raw_tensor(path, key):
    path = Path(path)
    st = sorted(path.glob("*.safetensors"))
    if st:
        from safetensors import safe_open
        for f in st:
            with safe_open(str(f), "pt") as fh:
                if key in fh.keys():
                    return fh.get_tensor(key).float()
    for f in sorted(path.glob("*.bin")):
        sd = torch.load(str(f), map_location="cpu", weights_only=True, mmap=True)
        if key in sd:
            return sd[key].float()
    raise KeyError(key)


def check_weights(path, model, info):
    """Guard against silent re-initialisation or tying of the read-out when old checkpoints are loaded."""
    missing = [k for k in info.get("missing_keys", []) if "rotary" not in k and "masked_bias" not in k]
    if missing:
        raise RuntimeError(f"missing weights: {missing[:5]}")
    W = model.get_output_embeddings().weight.detach().float()
    E = model.get_input_embeddings().weight.detach().float()
    if not torch.equal(W, raw_tensor(path, "embed_out.weight")):
        raise RuntimeError("read-out weights differ from the checkpoint")
    if W.data_ptr() == E.data_ptr() or torch.equal(W, E):
        raise RuntimeError("read-out tied to the input embedding")


class Bf16Linear(torch.nn.Module):
    """A linear layer whose matrix multiply runs in bfloat16; bias, input and output stay float32."""

    def __init__(self, lin):
        super().__init__()
        self.w = lin.weight.detach().bfloat16()
        self.b = None if lin.bias is None else lin.bias.detach().float()

    def forward(self, x):
        y = torch.nn.functional.linear(x.bfloat16(), self.w).float()
        return y if self.b is None else y + self.b


def lin16(model):
    """Mode 'lin16': bfloat16 only in the four linear layers of each block. Attention scores, softmax, rotary
    embeddings, layer norms, the residual stream and the read-out stay float32 (Addendum G)."""
    for L in model.gpt_neox.layers:
        L.mlp.dense_h_to_4h = Bf16Linear(L.mlp.dense_h_to_4h)
        L.mlp.dense_4h_to_h = Bf16Linear(L.mlp.dense_4h_to_h)
        L.attention.query_key_value = Bf16Linear(L.attention.query_key_value)
        L.attention.dense = Bf16Linear(L.attention.dense)
    return model


@torch.no_grad()
def score_dir(path, tokens, mode="fp32", want_feat=False, batch=4):
    from transformers import GPTNeoXForCausalLM
    model, info = GPTNeoXForCausalLM.from_pretrained(str(path), dtype=torch.float32, output_loading_info=True)
    model.eval()
    W = model.get_output_embeddings().weight.detach().float()
    check_weights(path, model, info)
    if mode == "lin16":
        lin16(model)
    elif mode != "fp32":
        raise ValueError(mode)
    S, L = tokens.shape
    d = W.shape[1]
    out = np.empty((S, L - 1), np.float32)
    feats = np.empty((S, L - 1, d), np.float16) if want_feat else None
    for s0 in range(0, S, batch):
        ids = torch.from_numpy(tokens[s0:s0 + batch].astype(np.int64))
        h = model.gpt_neox(input_ids=ids).last_hidden_state
        h = h.float()[:, :-1].reshape(-1, d)
        tgt = ids[:, 1:].reshape(-1)
        res = []
        for r0 in range(0, h.shape[0], 1024):
            z = h[r0:r0 + 1024] @ W.T
            res.append(torch.logsumexp(z, -1) - z.gather(1, tgt[r0:r0 + 1024, None])[:, 0])
        n = ids.shape[0]
        out[s0:s0 + n] = torch.cat(res).reshape(n, L - 1).numpy()
        if want_feat:
            feats[s0:s0 + n] = h.reshape(n, L - 1, d).numpy().astype(np.float16)
    return out, feats, W.numpy()


@torch.no_grad()
def score_window_dir(path, tokens, mode="fp32", window=128, stride=64, batch=32):
    """Per-token losses with the context cut to the previous `stride`..`window`-1 tokens (Addendum H).
    Chunks of `window` tokens start every `stride` tokens; each target is scored once, in the chunk where it has
    at least `stride` tokens of context (targets in the first chunk keep their full, shorter context)."""
    from transformers import GPTNeoXForCausalLM
    model, info = GPTNeoXForCausalLM.from_pretrained(str(path), dtype=torch.float32, output_loading_info=True)
    model.eval()
    W = model.get_output_embeddings().weight.detach().float()
    check_weights(path, model, info)
    if mode == "lin16":
        lin16(model)
    S, L = tokens.shape
    starts = list(range(0, L - window + 1, stride))
    assert starts[-1] + window == L, "window and stride must tile the sequence"
    out = np.full((S, L - 1), np.nan, np.float32)
    chunks = [(s, c) for s in range(S) for c in starts]
    for b in range(0, len(chunks), batch):
        part = chunks[b:b + batch]
        ids = torch.from_numpy(np.stack([tokens[s, c:c + window] for s, c in part]).astype(np.int64))
        h = model.gpt_neox(input_ids=ids).last_hidden_state.float()[:, :-1].reshape(-1, W.shape[1])
        tgt = ids[:, 1:].reshape(-1)
        res = []
        for r0 in range(0, h.shape[0], 1024):
            z = h[r0:r0 + 1024] @ W.T
            res.append(torch.logsumexp(z, -1) - z.gather(1, tgt[r0:r0 + 1024, None])[:, 0])
        loss = torch.cat(res).reshape(len(part), window - 1).numpy()
        for (s, c), row in zip(part, loss):
            keep = np.arange(window - 1) + 1 >= (0 if c == 0 else stride)
            out[s, c + np.flatnonzero(keep)] = row[keep]
    assert not np.isnan(out).any()
    return out


def window_path(name, split, step):
    return RES / "loss_window" / name / split / f"step{step}.npy"


def run_window(name, split, step, mode="fp32"):
    """Short-context losses for one checkpoint, scored in a fresh process."""
    if window_path(name, split, step).exists():
        return
    path = fetch(name, step)
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_window", name, split, str(step),
                        "--mode", mode, "--path", str(path)])
    shutil.rmtree(path, ignore_errors=True)
    if r.returncode != 0:
        raise RuntimeError(f"window scoring {name} {split} step{step} failed ({r.returncode})")


def run(name, split, steps, feat=False, mode="fp32", window=False):
    """Score several checkpoints of one model, downloading the next while scoring the current.
    With window=True each downloaded checkpoint is also scored with short context, so it is fetched once."""
    toks = text(split)
    todo = [s for s in steps if not loss_path(name, split, s).exists()
            or (feat and s == FINAL and not feat_path(name, split, s).exists())
            or (window and not window_path(name, split, s).exists())]
    if not todo:
        return
    box = {}

    def get(i):
        try:
            box[i] = fetch(name, todo[i])
        except Exception as e:  # noqa: BLE001
            box[i] = e

    th = threading.Thread(target=get, args=(0,))
    th.start()
    for i, step in enumerate(todo):
        th.join()
        path = box.pop(i)
        if i + 1 < len(todo):
            th = threading.Thread(target=get, args=(i + 1,))
            th.start()
        if isinstance(path, Exception):
            print(f"FAILED {name} step{step}: {path}", flush=True)
            continue
        want = feat and step == FINAL
        # Each checkpoint is scored in a fresh process: memory freed by a model is not always returned
        # to the system, and a long run in one process was killed for lack of memory.
        cmd = [sys.executable, str(Path(__file__).resolve()), "_one", name, split, str(step), "--mode", mode,
               "--path", str(path)] + (["--feat"] if want else [])
        r = subprocess.run(cmd) if (not loss_path(name, split, step).exists() or want) else None
        if (r is None or r.returncode == 0) and window and not window_path(name, split, step).exists():
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_window", name, split, str(step),
                                "--mode", mode, "--path", str(path)])
        shutil.rmtree(path, ignore_errors=True)
        if r is not None and r.returncode != 0:
            raise RuntimeError(f"scoring {name} {split} step{step} failed ({r.returncode})")


def one(name, split, step, mode, path, feat):
    """Score one downloaded checkpoint and save its losses (and features at the final step if asked)."""
    t0 = time.time()
    loss, feats, W = score_dir(path, text(split), mode=mode, want_feat=feat)
    p = loss_path(name, split, step)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npy")
    np.save(tmp, loss)
    tmp.rename(p)
    if feat:
        feat_path(name, split, step).parent.mkdir(parents=True, exist_ok=True)
        np.save(feat_path(name, split, step), feats)
        if not unembed_path(name, step).exists():
            np.save(unembed_path(name, step), W)
    print(f"{name} {split} step{step} [{mode}]: mean loss {loss.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)


def precision(name, step=FINAL, split="check"):
    """Technical check (Addendum G): the same checkpoint scored in float32 and in mode 'lin16'."""
    toks = text(split)
    path = fetch(name, step)
    t0 = time.time()
    a, _, _ = score_dir(path, toks, mode="fp32")
    t1 = time.time()
    b, _, _ = score_dir(path, toks, mode="lin16")
    t2 = time.time()
    shutil.rmtree(path, ignore_errors=True)
    d = np.abs(b.astype(np.float64) - a)
    res = dict(model=name, step=step, mode="lin16", tokens=int(d.size), mean_fp32=float(a.mean()),
               mean_lin16=float(b.mean()), mean_abs_diff=float(d.mean()), p99_abs_diff=float(np.percentile(d, 99)),
               max_abs_diff=float(d.max()), sd_loss=float(a.std()), seconds_fp32=round(t1 - t0, 1),
               seconds_lin16=round(t2 - t1, 1))
    out = RES / "precision.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old[f"{name}_step{step}_lin16"] = res
    out.write_text(json.dumps(old, indent=1))
    print(json.dumps(res), flush=True)
    return res


def means(name, split, steps=None):
    steps = steps or scored_steps(name, split)
    return {s: float(np.load(loss_path(name, split, s)).mean()) for s in steps}


def bracket(m, target):
    """First pair of scored checkpoints (a, b) with mean(a) > target >= mean(b)."""
    steps = sorted(m)
    for a, b in zip(steps, steps[1:]):
        if m[a] > target >= m[b]:
            return a, b
    return None


def refine(name, split, targets, max_gap=1000, mode="fp32"):
    """Score extra checkpoints until every target mean is bracketed by neighbouring available steps."""
    avail = available_steps()
    while True:
        m = means(name, split)
        extra = set()
        for t in targets:
            br = bracket(m, t)
            if br is None:
                print(f"target {t:.4f} not bracketed by {name}; range {min(m.values()):.4f}..{max(m.values()):.4f}")
                continue
            a, b = br
            inside = [s for s in avail if a < s < b]
            if inside and b - a > max_gap:
                extra.add(inside[len(inside) // 2])
        if not extra:
            return m
        run(name, split, sorted(extra), mode=mode)


def discover():
    """Which independent training runs exist (with checkpoints), using plain file requests only."""
    sizes = ["14m", "31m", "70m", "160m", "410m"]
    info = {"indep": {}, "checked": {}}
    for s in sizes:
        base = f"pythia-{s}"
        for cand in [f"{base}-seed1", f"{base}-data-seed1", f"{base}-weight-seed1", f"{base}-deduped"]:
            ok = True
            for rev in ["step143000", "step1000"]:
                try:
                    _get(cand, rev, "config.json", CACHE / "probe" / cand / rev)
                    info["checked"][f"{cand}@{rev}"] = "ok"
                except _missing() as e:
                    info["checked"][f"{cand}@{rev}"] = type(e).__name__
                    ok = False
                    break
            if ok:
                info["indep"][base] = cand
                break
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "runs.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "run", "refine", "_one", "_window", "window"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("split", nargs="?")
    ap.add_argument("steps", nargs="*", type=int)
    ap.add_argument("--targets", nargs="*", type=float)
    ap.add_argument("--feat", action="store_true")
    ap.add_argument("--mode", default="fp32", choices=["fp32", "lin16"])
    ap.add_argument("--path")
    ap.add_argument("--window", action="store_true", help="with run: also score each checkpoint with short context")
    a = ap.parse_args()
    if a.cmd == "discover":
        discover()
    elif a.cmd == "_one":
        one(a.model, a.split, a.steps[0], a.mode, a.path, a.feat)
    elif a.cmd == "_window":
        t0 = time.time()
        loss = score_window_dir(a.path, text(a.split), mode=a.mode)
        p = window_path(a.model, a.split, a.steps[0])
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, loss)
        print(f"{a.model} {a.split} step{a.steps[0]} [{a.mode}, short context]: mean loss {loss.mean():.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    elif a.cmd == "window":
        for st in a.steps:
            run_window(a.model, a.split, st, mode=a.mode)
    elif a.cmd == "run":
        run(a.model, a.split, a.steps, feat=a.feat, mode=a.mode, window=a.window)
    else:
        print(json.dumps(refine(a.model, a.split, a.targets), indent=1))
