"""Bottom line (after the review of 29 Dec): the split of Addendum I with losses capped at 20 nats and the JSON page
(document 37) left out, plus how much of each model's per-token behaviour two runs share at all.

    python pythia/bottomline.py [--boot 300]

Outputs: results/pythia/bottomline.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase4 as P4  # noqa: E402
from analyse import load_loss  # noqa: E402
from common import RES, TEST_MODELS  # noqa: E402

CAP = 20.0


def main(n_boot):
    D, _ = P4.setup()
    for k in ["traj", "traj2"]:
        D[k] = np.minimum(D[k], CAP)
    for k in ["ref_final", "ref2_final"]:
        D[k] = np.minimum(D[k], CAP)
    D["m"] = D["m"] & (D["doc"] != 37)
    rng = np.random.default_rng(7)
    out = {}
    for name in TEST_MODELS + ["pythia-410m"]:
        for step in ([143000, 100000] if name == "pythia-160m" else [143000]):
            y0 = np.minimum(load_loss(name, step), CAP)
            y1 = np.minimum(load_loss(name + "-seed1", step), CAP)
            m = D["m"]

            def shared(w):
                cov, v0, v1 = P4.wstats(y0[m], y1[m], w[m])
                return {"shared_share": cov / ((v0 + v1) / 2)}
            row = P4.boot_dict(shared, D, n_boot, rng)
            if name != "pythia-410m":
                row.update(P4.boot_dict(lambda w: P4.decompose(D, y0, y1, w), D, n_boot, rng))
                e = row
                rep = e["path_share"]["est"] + e["systematic_share"]["est"]
                row["early_share_of_reproducible"] = e["path_share"]["est"] / rep
            out[f"{name}@{step}"] = row
            print(name, step, {k: round(v["est"], 3) if isinstance(v, dict) else round(v, 3) for k, v in row.items()
                               if k in ("shared_share", "path_share", "systematic_share", "noise_share",
                                        "early_share_of_reproducible")}, flush=True)
    (RES / "bottomline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    main(ap.parse_args().boot)
