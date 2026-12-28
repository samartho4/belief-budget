"""Per-token losses of Pythia checkpoints on the packed text sets.

    python pythia/score.py discover                       # which runs and checkpoints exist -> results/pythia/runs.json
    python pythia/score.py run MODEL SPLIT STEP [STEP ...] [--feat] [--fp32]
    python pythia/score.py refine MODEL SPLIT --targets T1 T2 ...   # add checkpoints until each target is bracketed

Each checkpoint is downloaded into its own folder, scored, and deleted; the next one downloads while the
current one is scored. Results: results/pythia/loss/MODEL/SPLIT/stepN.npy, float32, shape (sequences, 1023):
loss in nats of token t+1 given tokens 0..t.

Matrix multiplies inside the network run in bfloat16 (fp32 accumulation); the final read-out and the
log-softmax run in float32 (Addendum G records the check of this choice).
"""
import argparse
import json
import shutil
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


def fetch(name, step):
    from huggingface_hub import HfApi, snapshot_download
    d = CACHE / "ckpt" / f"{name}_step{step}"
    if (d / "done").exists():
        return d
    files = HfApi().list_repo_files(repo(name), revision=f"step{step}")
    weights = [f for f in files if f.endswith(".safetensors")] or [f for f in files if f.endswith(".bin")]
    if not weights:
        raise RuntimeError(f"no weights for {name} step{step}: {files}")
    for attempt in range(4):
        try:
            snapshot_download(repo(name), revision=f"step{step}", local_dir=str(d),
                              allow_patterns=["config.json"] + weights)
            break
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print(f"  download retry {name} step{step}: {type(e).__name__} {e}", flush=True)
            time.sleep(20 * (attempt + 1))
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
        sd = torch.load(str(f), map_location="cpu", weights_only=True)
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


@torch.no_grad()
def score_dir(path, tokens, bf16=True, want_feat=False, batch=4):
    from transformers import GPTNeoXForCausalLM
    model, info = GPTNeoXForCausalLM.from_pretrained(str(path), dtype=torch.float32, output_loading_info=True)
    model.eval()
    W = model.get_output_embeddings().weight.detach().float()
    check_weights(path, model, info)
    S, L = tokens.shape
    d = W.shape[1]
    out = np.empty((S, L - 1), np.float32)
    feats = np.empty((S, L - 1, d), np.float16) if want_feat else None
    for s0 in range(0, S, batch):
        ids = torch.from_numpy(tokens[s0:s0 + batch].astype(np.int64))
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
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


def run(name, split, steps, feat=False, bf16=True):
    """Score several checkpoints of one model, downloading the next while scoring the current."""
    toks = text(split)
    todo = [s for s in steps if not loss_path(name, split, s).exists()
            or (feat and s == FINAL and not feat_path(name, split, s).exists())]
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
        t0 = time.time()
        want = feat and step == FINAL
        loss, feats, W = score_dir(path, toks, bf16=bf16, want_feat=want)
        p = loss_path(name, split, step)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, loss)
        if want:
            np.save(feat_path(name, split, step), feats)
            if not unembed_path(name, step).exists():
                np.save(unembed_path(name, step), W)
        shutil.rmtree(path, ignore_errors=True)
        print(f"{name} {split} step{step}: mean loss {loss.mean():.4f} ({time.time() - t0:.0f}s)", flush=True)


def precision(name, step=FINAL, split="check"):
    """Technical check (Addendum G): the same checkpoint scored in float32 and in bfloat16."""
    toks = text(split)
    path = fetch(name, step)
    t0 = time.time()
    a, _, _ = score_dir(path, toks, bf16=False)
    t1 = time.time()
    b, _, _ = score_dir(path, toks, bf16=True)
    t2 = time.time()
    shutil.rmtree(path, ignore_errors=True)
    d = np.abs(b.astype(np.float64) - a)
    res = dict(model=name, step=step, tokens=int(d.size), mean_fp32=float(a.mean()), mean_bf16=float(b.mean()),
               mean_abs_diff=float(d.mean()), p99_abs_diff=float(np.percentile(d, 99)), max_abs_diff=float(d.max()),
               sd_loss=float(a.std()), seconds_fp32=round(t1 - t0, 1), seconds_bf16=round(t2 - t1, 1))
    out = RES / "precision.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old[f"{name}_step{step}"] = res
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


def refine(name, split, targets, max_gap=1000, bf16=True):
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
        run(name, split, sorted(extra), bf16=bf16)


def discover():
    from huggingface_hub import HfApi
    api = HfApi()
    names = sorted(m.id.split("/")[1] for m in api.list_models(author="EleutherAI", search="pythia", limit=2000))
    sizes = ["14m", "31m", "70m", "160m", "410m", "1b"]
    info = {"models": names, "indep": {}, "steps": {}}
    for s in sizes:
        base = f"pythia-{s}"
        for cand in [f"{base}-seed1", f"{base}-data-seed1", f"{base}-weight-seed1", f"{base}-deduped"]:
            if cand in names:
                info["indep"][base] = cand
                break
    for nm in [f"pythia-{s}" for s in sizes] + sorted(set(info["indep"].values())):
        if nm not in names:
            continue
        try:
            refs = api.list_repo_refs(repo(nm))
            steps = sorted(int(b.name[4:]) for b in refs.branches if b.name.startswith("step") and b.name[4:].isdigit())
            info["steps"][nm] = [len(steps), steps[:3], steps[-3:]]
        except Exception as e:  # noqa: BLE001
            info["steps"][nm] = str(e)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "runs.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "models"}, indent=1))
    print(len(names), "pythia repos;", [n for n in names if "seed" in n][:40])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["discover", "run", "refine"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("split", nargs="?")
    ap.add_argument("steps", nargs="*", type=int)
    ap.add_argument("--targets", nargs="*", type=float)
    ap.add_argument("--feat", action="store_true")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    if a.cmd == "discover":
        discover()
    elif a.cmd == "run":
        run(a.model, a.split, a.steps, feat=a.feat, bf16=not a.fp32)
    else:
        print(json.dumps(refine(a.model, a.split, a.targets), indent=1))
