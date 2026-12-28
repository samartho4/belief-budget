import sys, time, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/home/claude/belief-budget/pythia")
from common import RES, CACHE, repo
from huggingface_hub import hf_hub_download
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
name = sys.argv[1]
d = CACHE / "test_prec" / name
for f in ["config.json", "model.safetensors"]:
    hf_hub_download(repo(name), f, revision="step143000", local_dir=str(d))
from transformers import GPTNeoXForCausalLM
toks = np.load(RES / "text.npz")["check_tokens"][:4]
def run(model, ctx):
    W = model.get_output_embeddings().weight.detach().float()
    out = []
    with torch.no_grad():
        for s0 in range(0, len(toks), 2):
            ids = torch.from_numpy(toks[s0:s0+2].astype(np.int64))
            with ctx():
                h = model.gpt_neox(input_ids=ids).last_hidden_state
            h = h.float()[:, :-1].reshape(-1, W.shape[1]); tgt = ids[:, 1:].reshape(-1)
            z = h @ W.T
            out.append((torch.logsumexp(z, -1) - z.gather(1, tgt[:, None])[:, 0]).numpy())
    return np.concatenate(out)
import contextlib
class B16(torch.nn.Module):
    def __init__(self, lin):
        super().__init__(); self.w = lin.weight.detach().bfloat16(); self.b = None if lin.bias is None else lin.bias.detach().float()
    def forward(self, x):
        y = F.linear(x.bfloat16(), self.w).float()
        return y if self.b is None else y + self.b
def load():
    return GPTNeoXForCausalLM.from_pretrained(str(d), dtype=torch.float32).eval()
res = {}
m = load(); t = time.time(); ref = run(m, contextlib.nullcontext); res["fp32_s"] = round(time.time() - t, 1)
for variant in ["all_linear", "mlp_only"]:
    m = load()
    for L in m.gpt_neox.layers:
        L.mlp.dense_h_to_4h = B16(L.mlp.dense_h_to_4h); L.mlp.dense_4h_to_h = B16(L.mlp.dense_4h_to_h)
        if variant == "all_linear":
            L.attention.query_key_value = B16(L.attention.query_key_value); L.attention.dense = B16(L.attention.dense)
    t = time.time(); y = run(m, contextlib.nullcontext); el = time.time() - t
    dd = np.abs(y - ref)
    res[variant] = dict(mean_abs=float(dd.mean()), p99=float(np.percentile(dd, 99)), mean_shift=float((y - ref).mean()), seconds=round(el, 1))
print(name, json.dumps(res))
