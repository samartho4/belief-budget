# Does fp16 storage of checkpoints explain the checkpoint-specific ("fast") part? Perturb the stored fp16 weights by
# one rounding step (as a different fp32 master weight would round) and compare the per-token loss change with the
# checkpoint-to-checkpoint change variance (original 14m: about 0.08 per 1,000 steps). Local files only.
import os
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np, torch
torch.set_num_threads(1)
from transformers import GPTNeoXForCausalLM
P = "/home/claude/hf_cache/ckpt/pythia-14m_step64000"
toks = np.load("/home/claude/belief-budget/results/pythia/text.npz")["test_tokens"][:6].astype(np.int64)
model = GPTNeoXForCausalLM.from_pretrained(P, local_files_only=True, torch_dtype=torch.float32).eval()
def losses(mdl):
    with torch.no_grad():
        x = torch.tensor(toks)
        lg = mdl(x).logits[:, :-1].float()
        return torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").numpy()
base = losses(model)
ref = np.load("/home/claude/belief-budget/results/pythia/loss/pythia-14m/test/step64000.npy")[:6].reshape(-1)
print("match with stored scoring:", float(np.abs(base - ref).max()))
sd = {k: v.clone() for k, v in model.state_dict().items()}
rng = torch.Generator().manual_seed(0)
for trial in range(2):
    new = {}
    for k, v in sd.items():
        if v.dtype.is_floating_point and v.ndim >= 1:
            h = v.half()
            ulp = (torch.nextafter(h.abs(), torch.tensor(float("inf"), dtype=torch.float16)) - h.abs()).float()
            new[k] = v + (torch.rand(v.shape, generator=rng) - 0.5) * ulp   # a different rounding of the same master weight
        else:
            new[k] = v
    model.load_state_dict(new)
    l2 = losses(model)
    print(f"trial {trial}: var of per-token loss change from one fp16 rounding step: {np.var(l2 - base):.2e}; mean abs {np.abs(l2 - base).mean():.2e}")
