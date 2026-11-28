"""π0.5 training augmentation vs openpi's (augmax 0.4.1 through `model.preprocess_observation(rng, obs, train=True)`):
the reference augments a batch with its JAX keys; we redraw the same parameters from those keys (augmax's key
splits: per sample `split(rng, B)`; non-wrist: `split(k, 2)` -> geometric (`split(kg, 3)`: crop, resize, rotate) and
color; wrist: `split(k, 1)`; ColorJitter: `split(kj, 5)` -> brightness, contrast, hue, saturation, and
`bernoulli(kj, 0.5)`), feed them to our `augment` and compare the images. JAX and PyTorch kernels differ, so the
comparison is a tolerance (max |diff| in [-1, 1] units), not bits. Runs in envs/pi05_ref on the CPU:
  JAX_PLATFORMS=cpu ~/openram/envs/pi05_ref/bin/python scripts/parity/pi05_augment.py --n 16
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from openram.models.pi05.modeling_pi05 import AugmentParams, augment

KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def params(key, geometric: bool) -> AugmentParams:
    import jax

    if geometric:
        kg, kc = jax.random.split(key, 2)
        k_crop, _, k_rot = jax.random.split(kg, 3)
        crop = jax.random.uniform(k_crop, [2], minval=np.array([-6.0, -6.0]), maxval=np.array([6.0, 6.0]))
        theta = jax.random.uniform(k_rot, minval=math.radians(-5), maxval=math.radians(5))
    else:
        (kc,) = jax.random.split(key, 1)
    (kj,) = jax.random.split(kc, 1)
    keys = jax.random.split(kj, 5)
    amount = [
        float(jax.random.uniform(k, minval=-s, maxval=s)) for k, s in zip(keys[:3], (0.3, 0.4, 0.1), strict=True)
    ]
    t = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
    return AugmentParams(
        crop=torch.tensor(np.asarray(crop), dtype=torch.float32)[None] if geometric else None,
        theta=t(float(theta)) if geometric else None, brightness=t(amount[0]), contrast=t(amount[1]), hue=t(amount[2]),
        apply=torch.tensor([bool(jax.random.bernoulli(kj, 0.5))]),
    )  # fmt: skip


def main() -> None:
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    n = ap.parse_args().n
    rng = np.random.default_rng(0)
    # smooth random images (as camera images), in [-1, 1]
    base = rng.uniform(-1, 1, (n, 3, 28, 28, 3)).astype(np.float32)
    images = {k: np.asarray(jax.image.resize(base[:, i], (n, 224, 224, 3), "linear")) for i, k in enumerate(KEYS)}
    obs = _model.Observation(images={k: jnp.asarray(v) for k, v in images.items()},
                             image_masks={k: jnp.ones(n, bool) for k in KEYS}, state=jnp.zeros((n, 32)))  # fmt: skip
    key = jax.random.key(42)
    out = _model.preprocess_observation(key, obs, train=True)
    worst, applied = 0.0, 0
    for s, k in enumerate(KEYS[:2]):
        for i, sub in enumerate(jax.random.split(key, n)):
            p = params(sub, geometric=s == 0)
            applied += int(p.apply[0])
            ours = augment(torch.from_numpy(images[k][i : i + 1]).permute(0, 3, 1, 2), p).permute(0, 2, 3, 1)[0]
            worst = max(worst, float(np.abs(ours.numpy() - np.asarray(out.images[k][i])).max()))
    print(f"{2 * n} images ({applied} with color jitter): max |ours - augmax| = {worst:.3e} (in [-1, 1] units)")


if __name__ == "__main__":
    main()
