"""π0.5 reference side (openpi @215abfb, its PyTorch policy, eager), in envs/pi05_ref from openpi's root
(scripts/setup_pi05_ref.sh). The policy is openpi's `create_trained_policy` on `pi05_libero` with
`pytorch_compile_mode=None` (eager) and the bf16 conversion of the released checkpoint.

  tokenizer <out.json>   PaliGemma SentencePiece model -> `tokenizers` file (our processor's), checked against openpi's
                         `PaligemmaTokenizer` on every LIBERO / LIBERO-90 instruction and the dataset's tasks.
  dump <out.pt>          network-level fixtures on dataset frames, from openpi's own functions called stage by stage
                         (as `PI0Pytorch.sample_actions`): transformed inputs, SigLIP features per slot, prefix
                         embeddings / mask, the 18-layer prefix K / V, every Euler step's time, x_t and velocity, the
                         model-space actions and `Policy.infer`'s float64 env actions (checked equal to the stages).
  serve <calls_dir>      openpi's websocket policy server whose `infer` gets the noise of our eval (a fresh CPU
                         `torch.Generator(seed)` per call) and records every call (inputs, env actions) for the
                         closed-loop comparison; drive it with openpi's unchanged examples/libero/main.py.
  CUDA_VISIBLE_DEVICES=2 OPENPI_DATA_HOME=~/openram/models XLA_PYTHON_CLIENT_PREALLOCATE=false \\
      ~/openram/envs/pi05_ref/bin/python ~/openram/repo/scripts/parity/pi05_ref.py dump ~/openram/runs/pi05_fix/net.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

OPENRAM = Path(os.path.expanduser("~/openram"))
CKPT = OPENRAM / "models/openpi-assets/checkpoints/pi05_libero_pytorch"
DATA = OPENRAM / "data/lerobot/physical-intelligence/libero"
LIBERO = OPENRAM / "third_party/openpi/third_party/libero/libero/libero"
SEED = 7  # our eval's per-call generator seed under the openpi protocol (= its env seed)


def policy():
    from openpi.policies import policy_config
    from openpi.training import config as _config

    cfg = _config.get_config("pi05_libero")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    return policy_config.create_trained_policy(cfg, CKPT, pytorch_device="cuda")


def prompts() -> list[str]:
    """Every LIBERO instruction (the bddl files' `:language`), and the dataset's tasks."""
    out = {re.search(r"\(:language ([^)]*)\)", f.read_text()).group(1).strip()  # type: ignore[union-attr]
           for f in LIBERO.glob("bddl_files/*/*.bddl")}  # fmt: skip
    out |= {json.loads(x)["task"] for x in (DATA / "meta/tasks.jsonl").read_text().splitlines() if x}
    return sorted(out)


def tokenizer(out: str) -> None:
    from openpi.models.tokenizer import PaligemmaTokenizer
    from tokenizers import Tokenizer

    from openram.models.pi05.convert_pi05_checkpoint import convert_tokenizer

    sp = OPENRAM / "models/big_vision/paligemma_tokenizer.model"
    convert_tokenizer(sp, out)
    tok, ref = Tokenizer.from_file(out), PaligemmaTokenizer(200)
    texts = prompts()
    extra = ["", "  x_y\nz  ", "Put 2 bowls (left) on the plate; then open the drawer!", "ÄÖÜ ß 字 🙂"]
    for p in texts + extra:
        ids, mask = ref.tokenize(p)
        clean = p.strip().replace("_", " ").replace("\n", " ")
        ours = [2, *tok.encode(clean, add_special_tokens=False).ids, *tok.encode("\n", add_special_tokens=False).ids]
        assert ours == ids[mask].tolist(), (p, ours, ids[mask].tolist())
    print(f"tokenizer: {len(texts)} LIBERO prompts + {len(extra)} others identical to openpi's PaligemmaTokenizer")


def frames(n: int) -> list[dict]:
    """`n` dataset frames from episodes spread over the dataset, prepared as openpi's LIBERO client prepares env
    frames (PIL-bilinear 224², uint8)."""
    import pandas as pd
    from openpi_client import image_tools
    from PIL import Image

    tasks = {
        json.loads(x)["task_index"]: json.loads(x)["task"]
        for x in (DATA / "meta/tasks.jsonl").read_text().splitlines()
        if x
    }
    out = []
    for ep in np.linspace(0, 1692, n).astype(int):
        df = pd.read_parquet(DATA / f"data/chunk-{ep // 1000:03d}/episode_{ep:06d}.parquet")
        row = df.iloc[min(30, len(df) - 1)]

        def img(col, row=row):
            im = np.asarray(Image.open(io.BytesIO(row[col]["bytes"])).convert("RGB"))
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(im, 224, 224))

        out.append({"observation/image": img("image"), "observation/wrist_image": img("wrist_image"),
                    "observation/state": np.asarray(row["state"], dtype=np.float32),
                    "prompt": tasks[int(row["task_index"])]})  # fmt: skip
    return out


def noise(seed: int = SEED) -> torch.Tensor:
    return torch.randn((1, 10, 32), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def dump(out: str, n: int) -> None:
    import jax
    from openpi.models import model as _model

    pol = policy()
    m = pol._model
    pg = m.paligemma_with_expert
    records = []
    for obs in frames(n):
        rec: dict = {"obs": obs}
        inputs = pol._input_transform(jax.tree.map(lambda x: x, obs))
        inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to("cuda")[None, ...], inputs)
        observation = _model.Observation.from_dict(inputs)
        images, img_masks, tokens, token_mask, state = m._preprocess_observation(observation, train=False)
        rec |= {"images": [x.cpu() for x in images], "image_masks": [x.cpu() for x in img_masks],
                "tokens": tokens.cpu(), "token_mask": token_mask.cpu()}  # fmt: skip
        rec["image_features"] = [pg.embed_image(x).cpu() for x in images]
        prefix, prefix_pad, prefix_att = m.embed_prefix(images, img_masks, tokens, token_mask)
        rec |= {"prefix": prefix.cpu(), "prefix_pad": prefix_pad.cpu()}
        mask4d = m._prepare_attention_masks_4d(_att2d(prefix_pad, prefix_att))
        pg.paligemma.language_model.config._attn_implementation = "eager"
        _, cache = pg.forward(attention_mask=mask4d, position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
                              past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)  # fmt: skip
        rec["kv"] = [(cache[i][0].cpu(), cache[i][1].cpu()) for i in range(len(cache))]
        x = noise().to("cuda")
        dt = torch.tensor(-0.1, dtype=torch.float32, device="cuda")
        t = torch.tensor(1.0, dtype=torch.float32, device="cuda")
        steps = []
        while t >= -dt / 2:
            v = m.denoise_step(state, prefix_pad, cache, x, t.expand(1))
            steps.append({"t": t.clone().cpu(), "x_t": x.cpu(), "v": v.cpu()})
            x = x + dt * v
            t += dt
        rec |= {"steps": steps, "actions": x.cpu()}
        rec["env_actions"] = pol.infer(obs, noise=noise().numpy())["actions"]
        assert np.array_equal(rec["env_actions"], pol._output_transform({"state": state[0].cpu().numpy(),
                                                                          "actions": x[0].cpu().numpy()})["actions"])  # fmt: skip
        records.append(rec)
        print(obs["prompt"], rec["env_actions"][0], flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, out)


def _att2d(pad, att):
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    return make_att_2d_masks(pad, att)


def serve(calls_dir: str, port: int) -> None:
    """openpi's `serve_policy.main`, with `infer` given our eval's noise and recording each call."""
    from openpi.serving import websocket_policy_server

    pol = policy()
    out = Path(calls_dir)
    out.mkdir(parents=True, exist_ok=True)
    infer, count = pol.infer, [0]

    def recorded(obs: dict, **kw) -> dict:
        result = infer(obs, noise=noise().numpy())
        rec = {"obs": obs, "env_actions": result["actions"],
               "sha1": {k: hashlib.sha1(np.ascontiguousarray(v)).hexdigest() for k, v in obs.items() if "image" in k}}  # fmt: skip
        torch.save(rec, out / f"{count[0]:06d}.pt")
        count[0] += 1
        return result

    pol.infer = recorded  # type: ignore[method-assign]
    websocket_policy_server.WebsocketPolicyServer(policy=pol, host="0.0.0.0", port=port, metadata={}).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenizer", "dump", "serve"])
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    {"tokenizer": lambda: tokenizer(a.out), "dump": lambda: dump(a.out, a.n), "serve": lambda: serve(a.out, a.port)}[
        a.cmd
    ]()
