"""Grids of per-token losses for the two rules that need the reference's full predictions.

    python pythia/bestcode.py      # -> results/pythia/grids.npz

best code: the reference's final read-out features h pass through a rank-k map before the reference's own
read-out W. The map minimises the second-order (Fisher) approximation of KL(reference || bottleneck) on the
`fit` text: with G = E[W^T (diag p - p p^T) W] and C = Cov(h), the best rank-k map keeps the top k
eigenvectors of G^1/2 C G^1/2 (the weak-signal version of the best d-number code in the toy study).
hedging: the reference's final predictions at softmax temperature tau.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FINAL, REF, RES, feat_path, loss_path, unembed_path  # noqa: E402

torch.set_num_threads(2)
K_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
T_GRID = np.round(np.geomspace(1.0, 8.0, 48), 4)


def fisher_basis(Hf, W, chunk=1024):
    N, d = Hf.shape
    mu = Hf.mean(0)
    X = Hf - mu
    C = (X.T @ X) / N
    pbar = torch.zeros(W.shape[0], dtype=torch.float64)
    M2 = torch.zeros(d, d, dtype=torch.float64)
    for r in range(0, N, chunk):
        p = torch.softmax(Hf[r:r + chunk] @ W.T, -1)
        pbar += p.sum(0).double()
        wb = (p @ W).double()
        M2 += wb.T @ wb
    Wd = W.double()
    G = (Wd.T * (pbar / N)) @ Wd - M2 / N
    G = (G + G.T) / 2
    lam, U = torch.linalg.eigh(G)
    lam = torch.clamp(lam, min=float(lam.max()) * 1e-8)
    Gh = (U * lam.sqrt()) @ U.T
    Gih = (U / lam.sqrt()) @ U.T
    Cy = Gh @ C.double() @ Gh
    ev, Q = torch.linalg.eigh((Cy + Cy.T) / 2)
    Q = Q[:, torch.argsort(ev, descending=True)]
    return mu, (Gh @ Q).float(), (Gih @ Q).float()


def main():
    W = torch.from_numpy(np.load(unembed_path(REF, FINAL))).float()
    Hf = torch.from_numpy(np.load(feat_path(REF, "fit", FINAL)).astype(np.float32)).reshape(-1, W.shape[1])
    mu, A, B = fisher_basis(Hf, W)
    del Hf
    Ht = torch.from_numpy(np.load(feat_path(REF, "test", FINAL)).astype(np.float32)).reshape(-1, W.shape[1])
    tgt = torch.from_numpy(np.load(RES / "text.npz")["test_tokens"][:, 1:].astype(np.int64)).reshape(-1)
    N, R = Ht.shape[0], 2048
    X = Ht - mu
    z0 = mu @ W.T
    code = np.empty((len(K_GRID), N), np.float32)
    for i, k in enumerate(K_GRID):
        M = B[:, :k].T @ W.T
        C = X @ A[:, :k]
        for r in range(0, N, R):
            z = z0 + C[r:r + R] @ M
            code[i, r:r + R] = (torch.logsumexp(z, -1) - z.gather(1, tgt[r:r + R, None])[:, 0]).numpy()
        print(f"best code k={k}: mean loss {code[i].mean():.4f}", flush=True)
    temp = np.empty((len(T_GRID), N), np.float32)
    for r in range(0, N, R):
        z = Ht[r:r + R] @ W.T
        zt = z.gather(1, tgt[r:r + R, None])[:, 0]
        for i, tau in enumerate(T_GRID):
            temp[i, r:r + R] = (torch.logsumexp(z / float(tau), -1) - zt / float(tau)).numpy()
    np.savez(RES / "grids.npz", code=code, temp=temp, k=np.array(K_GRID), tau=T_GRID)
    # Consistency: features were stored in float16, the reference's own losses were computed from float32 features.
    ref = np.load(loss_path(REF, "test", FINAL)).reshape(-1)
    chk = {"mean_abs_temp1_vs_ref": float(np.abs(temp[0] - ref).mean()),
           "mean_abs_fullrank_vs_ref": float(np.abs(code[-1] - ref).mean()),
           "mean_ref": float(ref.mean()), "mean_temp1": float(temp[0].mean()), "mean_fullrank": float(code[-1].mean())}
    (RES / "grids_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk), flush=True)


if __name__ == "__main__":
    main()
