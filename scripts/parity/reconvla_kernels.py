"""Do bf16 training kernels give the same bits under the reference's torch 2.1.2 (reconvla_ref env) and ours (2.7.1)?
Runs ReconVLA-shaped ops on fixed inputs and saves the outputs; `compare` diffs two runs.
  python reconvla_kernels.py run <out.pt>      (in each env, same GPU model)
  python reconvla_kernels.py compare <a.pt> <b.pt>
"""

import sys

import torch
import torch.nn.functional as F

if sys.argv[1] == "compare":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    for k in a:
        print(
            f"{k:28s} equal={torch.equal(a[k], b[k])} max|diff|={(a[k].float() - b[k].float()).abs().max().item():.3g}"
        )
    sys.exit()

g = torch.Generator().manual_seed(0)
dev = "cuda"


def rnd(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, generator=g).to(dev, dtype).requires_grad_()


out = {}
x, w = rnd(6672, 3584), rnd(18944, 3584)  # 8 samples x 834 tokens, Qwen2 gate_proj
y = F.linear(x, w)
y.float().square().mean().backward()
out |= {"linear_fwd": y.detach().cpu(), "linear_dx": x.grad.cpu(), "linear_dw": w.grad.cpu()}
q, k, v = rnd(8, 28, 834, 128), rnd(8, 28, 834, 128), rnd(8, 28, 834, 128)  # LLM attention, causal
o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
o.float().square().mean().backward()
out |= {"sdpa_fwd": o.detach().cpu(), "sdpa_dq": q.grad.cpu(), "sdpa_dk": k.grad.cpu()}
h = rnd(8, 3584, dtype=torch.float32)
lm = rnd(152064, 3584)
logits = F.linear(h.to(torch.bfloat16), lm).float()
out["lm_head_fwd"] = logits.detach().cpu()
out["randn_cuda_seed42"] = (torch.manual_seed(42), torch.randn(4, 16, 54, 54, device=dev))[1].cpu()
out["randint_cuda"] = torch.randint(1000, (32,), device=dev).float().cpu()
torch.save(out, sys.argv[2])
print("saved", torch.__version__)
