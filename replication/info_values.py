"""mean KL(p_k || uniform) in nats over 32 positions, by Monte Carlo over 400k sequences."""
import os
import json

import jax
import numpy as np

from process import Factor, exact_predictions, info, sample_factor

T, CHUNK, NCHUNK = 32, 20_000, 20

FACTORS = {
    "A_F1 n=2 eps=.03 u=.2749": Factor(2, 0.03, 0.2749),
    "A_F2 n=12 eps=.02 u=.6": Factor(12, 0.02, 0.6),
    "B1 n=2 eps=.10 u=.1046": Factor(2, 0.10, 0.1046),
    "B2_slow n=2 eps=.02 u=.1797": Factor(2, 0.02, 0.1797),
    "B2_fast n=2 eps=.21 u=.0172": Factor(2, 0.21, 0.0172),
    "C_P n=2 eps=.1 u=.2384": Factor(2, 0.10, 0.2384),
    "C_Q plain n=2 eps=.02 u=.25": Factor(2, 0.02, 0.25, False),
    "C_Q hard n=2 eps=.02 u=.25": Factor(2, 0.02, 0.25, True),
}


def main():
    out = {}
    for i, (name, f) in enumerate(FACTORS.items()):
        g = jax.jit(lambda k, f=f: info(exact_predictions(sample_factor(k, f, CHUNK, T), f)))
        per_seq, per_pos = [], np.zeros(T)
        for j in range(NCHUNK):
            v = np.asarray(g(jax.random.fold_in(jax.random.PRNGKey(1000 + i), j)), dtype=np.float64)
            per_seq.append(v.mean(1))
            per_pos += v.mean(0) / NCHUNK
        per_seq = np.concatenate(per_seq)
        m, se = per_seq.mean(), per_seq.std() / np.sqrt(len(per_seq))
        out[name] = {"mean": m, "se": se, "last_position": per_pos[-1], "per_position": per_pos.tolist()}
        print(f"{name:32s} mean={m:.5f} +- {se:.5f}   last position={per_pos[-1]:.5f}   log n={np.log(f.n):.4f}", flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "info_values.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
