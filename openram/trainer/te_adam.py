# Copied from TransformerEngine 2.2 (github.com/NVIDIA/TransformerEngine, Apache-2.0):
# transformer_engine/pytorch/csrc/extensions/multi_tensor/multi_tensor_adam.cu (`AdamCapturableMasterFunctor`).
"""Transformer Engine 2.2's FusedAdam (`capturable=True, master_weights=True`, AdamW mode) on float32 master weights:
its CUDA update, copied, compiled as TE compiles it (`--use_fast_math`: approximate division / square root / `pow`, so
no torch expression of the same formula matches it bit for bit). Cosmos Policy's reference optimizer. JIT-compiled on
first use (nvcc, ninja)."""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch.distributed.tensor import DTensor

# Copied from TransformerEngine 2.2 (Apache-2.0) transformer_engine/pytorch/csrc/extensions/multi_tensor/
# multi_tensor_adam.cu `AdamCapturableMasterFunctor` (adamw mode), one tensor per launch (chunk = block) instead of
# `multi_tensor_apply`'s tensor lists; the bf16 parameter copy it also writes is not needed (FSDP casts the masters).
CUDA = r"""
#include <torch/extension.h>
#define BLOCK_SIZE 512
#define ILP 4
using MATH_T = float;

template <typename T, typename FULL_T>
__global__ void adam_capturable_master(int chunk_size, int n_total, const T *g_all, FULL_T *m_all, FULL_T *v_all,
                                       FULL_T *p_all, const float beta1, const float beta2, const int *step,
                                       const float epsilon, const float *lr, const float decay,
                                       const float *inv_scale) {
  float beta1_correction = 1.0f, beta2_correction = 1.0f;
  beta1_correction = 1 - pow(beta1, *step);
  beta2_correction = 1 - pow(beta2, *step);
  int chunk_idx = blockIdx.x;
  int n = n_total - chunk_idx * chunk_size;
  const T *g = g_all + chunk_idx * chunk_size;
  FULL_T *m = m_all + chunk_idx * chunk_size;
  FULL_T *v = v_all + chunk_idx * chunk_size;
  FULL_T *p_master = p_all + chunk_idx * chunk_size;
  for (int i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
    MATH_T r_g[ILP];
    MATH_T r_p[ILP];
    MATH_T r_m[ILP];
    MATH_T r_v[ILP];
#pragma unroll
    for (int ii = 0; ii < ILP; ii++) {
      int i = i_start + threadIdx.x + ii * blockDim.x;
      if (i < n && i < chunk_size) {
        r_g[ii] = static_cast<MATH_T>(g[i]) * (*inv_scale);
        r_p[ii] = static_cast<MATH_T>(p_master[i]);
        r_m[ii] = static_cast<MATH_T>(m[i]);
        r_v[ii] = static_cast<MATH_T>(v[i]);
      } else {
        r_g[ii] = MATH_T(0);
        r_p[ii] = MATH_T(0);
        r_m[ii] = MATH_T(0);
        r_v[ii] = MATH_T(0);
      }
    }
#pragma unroll
    for (int ii = 0; ii < ILP; ii++) {
      r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
      r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
      MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
      MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
      MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
      MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
      r_p[ii] = r_p[ii] - __fmul_rn(*lr, update);  // TE's build does not contract this one (its SASS: FMUL, FADD)
    }
#pragma unroll
    for (int ii = 0; ii < ILP; ii++) {
      int i = i_start + threadIdx.x + ii * blockDim.x;
      if (i < n && i < chunk_size) {
        p_master[i] = static_cast<FULL_T>(r_p[ii]);
        m[i] = static_cast<FULL_T>(r_m[ii]);
        v[i] = static_cast<FULL_T>(r_v[ii]);
      }
    }
  }
}

void adam_step(torch::Tensor g, torch::Tensor m, torch::Tensor v, torch::Tensor p, double beta1, double beta2,
               torch::Tensor step, double eps, torch::Tensor lr, double decay, torch::Tensor inv_scale) {
  const int chunk = 2048 * 32;
  const int n = p.numel();
  if (n == 0) return;
  adam_capturable_master<at::BFloat16, float><<<(n + chunk - 1) / chunk, BLOCK_SIZE>>>(
      chunk, n, g.data_ptr<at::BFloat16>(), m.data_ptr<float>(), v.data_ptr<float>(),
      p.data_ptr<float>(), (float)beta1, (float)beta2, step.data_ptr<int>(), (float)eps, lr.data_ptr<float>(),
      (float)decay, inv_scale.data_ptr<float>());
}
"""


SIGNATURE = """void adam_step(torch::Tensor g, torch::Tensor m, torch::Tensor v, torch::Tensor p, double beta1, double beta2,
               torch::Tensor step, double eps, torch::Tensor lr, double decay, torch::Tensor inv_scale)"""


@functools.cache
def _kernel() -> Any:
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        "openram_te_adam", cpp_sources=SIGNATURE + ";", cuda_sources=CUDA, functions=["adam_step"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )  # fmt: skip


class TEFusedAdam(torch.optim.Optimizer):
    """AdamW as TE 2.2's FusedAdam with master weights updates them: the parameters here are the float32 masters, their
    gradients the bf16-reduced values (cast to bf16: exact). Per parameter: `step` (int32, +1 per update), exp_avg,
    exp_avg_sq (float32, sharded as the parameter); the lr as a float32 device tensor (TE's capturable lr)."""

    def __init__(self, params, lr: float, betas: tuple[float, float], eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure=None):  # pyright: ignore[reportIncompatibleMethodOverride]
        local = lambda t: t.to_local() if isinstance(t, DTensor) else t  # noqa: E731
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.float32:
                    raise ValueError("TEFusedAdam updates float32 master weights")
                state = self.state[p]
                if not state:
                    state["step"] = torch.zeros(1, dtype=torch.int32, device=p.device)
                    state["exp_avg"], state["exp_avg_sq"] = torch.zeros_like(p), torch.zeros_like(p)
                state["step"] += 1
                lr = torch.tensor(group["lr"], dtype=torch.float32, device=p.device)
                one = torch.ones(1, dtype=torch.float32, device=p.device)
                g = local(p.grad).to(torch.bfloat16).contiguous()
                m, v = local(state["exp_avg"]), local(state["exp_avg_sq"])
                b1, b2 = group["betas"]
                _kernel().adam_step(
                    g, m, v, local(p), b1, b2, state["step"], group["eps"], lr, group["weight_decay"], one
                )
