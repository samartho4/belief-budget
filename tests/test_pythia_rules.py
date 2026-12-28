"""Checks of the Pythia rules (pythia/rules.py) and the scorer (pythia/score.py) on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pythia"))
import rules as R  # noqa: E402


def synth(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.uniform(4, 12, n)
    g = rng.gamma(2.0, 1.5, n) - 0.5
    ref = u - g
    steps = np.array([64, 512, 2000, 8000, 32000, 143000])
    frac = np.clip(rng.uniform(0, 1, n)[None] * 0 + np.linspace(0, 1, len(steps))[:, None] ** rng.uniform(.3, 3, n)[None], 0, 1)
    traj = u[None] - frac * g[None]
    temp = np.stack([ref + (tau - 1) * rng.uniform(0, 1, n) for tau in np.geomspace(1, 8, 12)])
    code = np.stack([ref + 5 / k * rng.uniform(0, 1, n) for k in [1, 2, 4, 8, 16, 32, 64]])
    D = dict(u=u, g=g, ref_final=ref, traj=traj, steps=steps, temp_grid=temp, code_grid=code,
             bigram=rng.integers(0, 20, n))
    y = ref + rng.uniform(0, 2.0, n)
    return y, D, rng


@pytest.mark.parametrize("weights", [False, True])
def test_every_rule_matches_the_mean(weights):
    y, D, rng = synth()
    w = rng.integers(0, 3, len(y)).astype(float) if weights else np.ones(len(y))
    P = R.all_rules(y, D, w)
    t = R.wmean(y, w)
    for k, p in P.items():
        assert p is not None, k
        assert abs(R.wmean(p, w) - t) < 1e-9, k


def test_water_filling_brute_force():
    y, D, rng = synth(400, 1)
    w = np.ones(len(y))
    p, theta = R.water_filling(D["ref_final"], D["g"], y.mean(), w)
    gp = np.maximum(D["g"], 0)
    thetas = np.linspace(0, gp.max(), 200001)
    F = np.array([np.minimum(gp, th).mean() for th in thetas[::1000]])
    need = y.mean() - D["ref_final"].mean()
    th_bf = thetas[::1000][np.argmin(abs(F - need))]
    assert abs(theta - th_bf) < gp.max() / 150


def test_drop_in_order_ties_share_evenly():
    ref = np.zeros(6)
    g = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0])
    key = np.array([0, 0, 1, 1, 2, 2])
    p, _ = R.drop_in_order(ref, g, key, 3.0 / 6, np.ones(6))
    assert np.allclose(p, [1, 1, .5, .5, 0, 0])


def test_learned_first_interpolates_between_checkpoints():
    traj = np.array([[4.0, 6.0], [2.0, 2.0], [1.0, 1.0]])
    p, (a, b, lam) = R.learned_first(traj, 3.0, np.ones(2))
    assert (a, b) == (0, 1) and abs(lam - 2 / 3) < 1e-12 and np.allclose(p, [8 / 3, 10 / 3])


def test_score_is_one_for_perfect_prediction_and_zero_for_null():
    y, D, _ = synth()
    w = np.ones(len(y))
    base = R.null(D["ref_final"], y.mean(), w)
    assert R.score(y, y, base, w) == 1.0
    assert abs(R.score(y, base, base, w)) < 1e-12


def test_scorer_loads_old_checkpoint_names(tmp_path):
    """A tiny GPT-NeoX saved with Pythia's key names ('embed_out') must load untied and score like a direct forward."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    import score as S
    cfg = GPTNeoXConfig(vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                        rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False, max_position_embeddings=64)
    torch.manual_seed(0)
    m = GPTNeoXForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.5)
    m.save_pretrained(tmp_path)
    sd = load_file(str(tmp_path / "model.safetensors"))
    sd = {("embed_out.weight" if k == "lm_head.weight" else k): v.contiguous() for k, v in sd.items()}
    save_file(sd, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    toks = np.random.default_rng(0).integers(0, 96, (3, 20)).astype(np.int32)
    loss, feats, W = S.score_dir(tmp_path, toks, mode="fp32", want_feat=True, batch=2)
    with torch.no_grad():
        logits = m(torch.from_numpy(toks.astype(np.int64))).logits[:, :-1]
        ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 96), torch.from_numpy(toks[:, 1:].astype(np.int64)).reshape(-1),
                                                reduction="none").reshape(3, 19).numpy()
    assert np.allclose(loss, ref, atol=1e-4)
    loss16, _, _ = S.score_dir(tmp_path, toks, mode="lin16", batch=2)
    assert np.abs(loss16 - ref).max() < 0.1


def test_full_rank_code_reproduces_the_logits():
    torch = pytest.importorskip("torch")
    import bestcode
    g = torch.Generator().manual_seed(0)
    W = torch.randn(300, 16, generator=g)
    H = torch.randn(2000, 16, generator=g) * 2 + 1
    mu, A, B = bestcode.fisher_basis(H, W, chunk=512)
    z = mu @ W.T + ((H - mu) @ A) @ (B.T @ W.T)
    assert torch.allclose(z, H @ W.T, atol=1e-3)
    # truncation keeps the directions that matter most: rank-k error falls with k
    errs = []
    for k in [1, 4, 8, 16]:
        zk = mu @ W.T + ((H - mu) @ A[:, :k]) @ (B[:, :k].T @ W.T)
        kl = (torch.softmax(H @ W.T, -1) * (torch.log_softmax(H @ W.T, -1) - torch.log_softmax(zk, -1))).sum(-1).mean()
        errs.append(float(kl))
    assert all(a > b for a, b in zip(errs, errs[1:])) and errs[-1] < 1e-6


def test_token_kinds_on_handmade_cases():
    import tokens as TK
    c = TK.classify
    assert c(" the", " cat", False) == "word"
    assert c(" the", " of", False) == "function"
    assert c(" President", " Obama", False) == "name"
    assert c(".", " The", False) == "function"          # sentence start: capital letter is not a name
    assert c("\n", "Paris", False) == "word"            # sentence start after a newline
    assert c(" Ob", "ama", False) == "piece"
    assert c(" in", " 1999", False) == "number"
    assert c(" (", ")", False) == "symbol"
    assert c(" said", " I", False) == "function"
    assert c(" the", " cat", True) == "copy"            # copy has priority over everything
    assert c(None, "Hello", False) == "word"            # document start
    assert set(TK.GROUP) == set(TK.KINDS)


def test_short_context_scorer_covers_every_token_once(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    import score as S
    cfg = GPTNeoXConfig(vocab_size=96, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                        rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False, max_position_embeddings=512)
    torch.manual_seed(1)
    m = GPTNeoXForCausalLM(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.5)
    m.save_pretrained(tmp_path)
    sd = load_file(str(tmp_path / "model.safetensors"))
    sd = {("embed_out.weight" if k == "lm_head.weight" else k): v.contiguous() for k, v in sd.items()}
    save_file(sd, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    toks = np.random.default_rng(1).integers(0, 96, (2, 256)).astype(np.int32)
    full, _, _ = S.score_dir(tmp_path, toks, mode="fp32", batch=2)
    short = S.score_window_dir(tmp_path, toks, mode="fp32", window=128, stride=64, batch=4)
    assert short.shape == full.shape and not np.isnan(short).any()
    assert np.allclose(short[:, :127], full[:, :127], atol=1e-4)      # first chunk: same context as the full pass
    # a later token scored with exactly its previous 64..127 tokens equals a direct pass over that window
    with torch.no_grad():
        ids = torch.from_numpy(toks[:1, 128:256].astype(np.int64))
        lg = m(ids).logits[0, :-1]
        direct = torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="none").numpy()
    assert np.allclose(short[0, 128 + 63:255], direct[63:], atol=1e-4)
