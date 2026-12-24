"""π0.5 optimizer semantics: our trainer's update (torch AdamW, `clip_grad_norm_`, `lr_multiplier(start=1 / (warmup +
1))`, EMA `mul_ / add_`) vs openpi's JAX one (`training/optimizer.py`: optax `clip_by_global_norm` + `adamw` with
`CosineDecaySchedule`, and `train_step`'s EMA), on the same float32 parameters and gradients for a few steps (some
clipped). Different libraries, so a tolerance: max relative difference of the parameters and the EMA. Runs in
envs/pi05_ref on the CPU:  JAX_PLATFORMS=cpu ~/openram/envs/pi05_ref/bin/python scripts/parity/pi05_optim.py
"""

from __future__ import annotations

import numpy as np
import torch

from openram.trainer.trainer import lr_multiplier

STEPS, WARMUP, PEAK, DECAY = 8, 3, 1e-3, 0.999


def main() -> None:
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.training import optimizer as _optimizer

    rng = np.random.default_rng(0)
    shapes = [(64, 32), (32,), (8, 8, 4)]
    w0 = [rng.normal(size=s).astype(np.float32) for s in shapes]
    grads = [
        [(rng.normal(size=s) * (0.05 if t % 2 else 1.0)).astype(np.float32) for s in shapes] for t in range(STEPS)
    ]

    schedule = _optimizer.CosineDecaySchedule(warmup_steps=WARMUP, peak_lr=PEAK, decay_steps=1000, decay_lr=PEAK)
    tx = _optimizer.create_optimizer(_optimizer.AdamW(clip_gradient_norm=1.0), schedule)
    params = [jnp.asarray(w) for w in w0]
    state, ema = tx.init(params), params
    for g in grads:
        updates, state = tx.update([jnp.asarray(x) for x in g], state, params)
        params = optax.apply_updates(params, updates)
        ema = jax.tree.map(lambda old, new: DECAY * old + (1 - DECAY) * new, ema, params)

    ours = [torch.nn.Parameter(torch.from_numpy(w.copy())) for w in w0]
    opt = torch.optim.AdamW(ours, lr=PEAK, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    our_ema = [p.detach().clone() for p in ours]
    for step, g in enumerate(grads):
        for p, x in zip(ours, g, strict=True):
            p.grad = torch.from_numpy(x.copy())
        for group in opt.param_groups:
            group["lr"] = PEAK * lr_multiplier(step, warmup=WARMUP, total=1000, min_ratio=1.0, start=1 / (WARMUP + 1))
        torch.nn.utils.clip_grad_norm_(ours, 1.0)
        opt.step()
        with torch.no_grad():
            for e, p in zip(our_ema, ours, strict=True):
                e.mul_(DECAY).add_(p, alpha=1 - DECAY)

    def rel(a, b):
        return max(
            float(np.abs(x.detach().numpy() - np.asarray(y)).max() / np.abs(np.asarray(y)).max())
            for x, y in zip(a, b, strict=True)
        )

    moved = max(float(np.abs(np.asarray(p) - w).max()) for p, w in zip(params, w0, strict=True))
    print(f"{STEPS} steps (moved up to {moved:.2e}): params max rel diff {rel(ours, params):.2e}, "
          f"EMA {rel(our_ema, ema):.2e}")  # fmt: skip


if __name__ == "__main__":
    main()
