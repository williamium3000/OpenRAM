"""VLA-JEPA inference parity, reference vs the converted policy in two processes (the reference env is py3.10,
openram needs 3.11+). On the JEPA server (GPU; flash-attn in both envs):

    source ~/openram/env.sh vlajepa_ref && PYTHONPATH=$HOME/openram/third_party/jepa/VLA-JEPA \\
        python scripts/parity/vla_jepa.py ref ~/openram/runs/vlajepa_parity
    source ~/openram/env.sh && PYTHONPATH=. \\
        python scripts/parity/vla_jepa.py ours ~/openram/runs/vlajepa_parity

`ref` rebuilds the released LIBERO model through the reference's own `baseframework.from_pretrained` (the run's
config.json with the VLM / encoder paths patched to this machine), applies the eval protocol's `.to(bfloat16)`
(`--use_bf16`), and runs `predict_action` on fixed observations after the client's cv2 INTER_AREA resize to 224 —
saving the embodied tokens and sampled actions, plus `AutoVideoProcessor`'s output on a random clip (the training
video path). `ours` repeats everything on the converted policy and demands bit equality."""

import shutil
import sys
from pathlib import Path

import numpy as np
import torch

CONVERTED = Path("~/openram/models/converted/vla_jepa_libero").expanduser()
RUN = Path("~/openram/models/ginwind/VLA-JEPA/LIBERO").expanduser()
QWEN = Path("~/openram/models/Qwen/Qwen3-VL-2B-Instruct").expanduser()
VJEPA = Path("~/openram/models/facebook/vjepa2-vitl-fpc64-256").expanduser()


def observations(n: int = 2) -> tuple[np.ndarray, list[str], np.ndarray]:
    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, (n, 2, 256, 256, 3), dtype=np.uint8)
    state = rng.uniform(-1, 1, (n, 1, 8))
    tasks = ["pick up the black bowl and place it on the plate", "open the top drawer of the cabinet"][:n]
    return images, tasks, state


def client_resize(images: np.ndarray) -> list[list[np.ndarray]]:
    """The LIBERO client's `_resize_image`: cv2 INTER_AREA to 224, per view."""
    import cv2

    return [[cv2.resize(v, (224, 224), interpolation=cv2.INTER_AREA) for v in sample] for sample in images]


def ref(out: Path) -> None:
    from omegaconf import OmegaConf
    from starVLA.model.framework.base_framework import baseframework
    from transformers import AutoVideoProcessor

    run = out / "ref_run"
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(str(RUN / "config.yaml"))
    cfg.framework.qwenvl.base_vlm = str(QWEN)
    cfg.framework.vj2_model.base_encoder = str(VJEPA)
    OmegaConf.save(cfg, str(run / "config.yaml"))
    shutil.copy(RUN / "dataset_statistics.json", run / "dataset_statistics.json")
    ckpt = run / "checkpoints" / "VLA-JEPA-LIBERO.pt"
    if not ckpt.exists():
        ckpt.symlink_to(RUN / "checkpoints" / "VLA-JEPA-LIBERO.pt")

    vla = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()

    images, tasks, state = observations()
    resized = client_resize(images)
    torch.manual_seed(11)
    result = vla.predict_action(batch_images=resized, instructions=tasks, state=state)

    clip = torch.from_numpy(np.random.default_rng(8).integers(0, 256, (8, 3, 256, 256), dtype=np.uint8).copy())
    processor = AutoVideoProcessor.from_pretrained(str(VJEPA))
    pixels = processor(videos=clip.numpy(), return_tensors="pt")["pixel_values_videos"][0]

    torch.save({
        "actions": torch.from_numpy(result["normalized_actions"]),
        "embodied": torch.from_numpy(result["embodied_action_tokens"]),
        "video_pixels": pixels,
    }, out / "e_fixtures.pt")  # fmt: skip
    print("REF_WRITTEN")


def ours(out: Path) -> None:
    from openram.models.auto import AutoPolicy, AutoProcessor
    from openram.models.vla_jepa import VLAJEPAPolicy, VLAJEPAProcessor

    f = torch.load(out / "e_fixtures.pt", map_location="cpu", weights_only=True)
    policy = AutoPolicy.from_pretrained(CONVERTED)
    assert isinstance(policy, VLAJEPAPolicy)
    policy = policy.to(torch.bfloat16).to("cuda").eval()  # the eval protocol's --use_bf16
    processor = AutoProcessor.from_pretrained(CONVERTED)
    assert isinstance(processor, VLAJEPAProcessor)

    images, tasks, state = observations()
    samples = [
        {
            "observation.images.image": torch.from_numpy(images[i, 0][None].copy()),
            "observation.images.wrist_image": torch.from_numpy(images[i, 1][None].copy()),
            "observation.state": torch.from_numpy(state[i].copy()),
            "task": tasks[i],
        }
        for i in range(len(tasks))
    ]
    inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in processor(samples, "infer").items()}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = policy.hidden(inputs)
        embodied = policy.gather(hidden, inputs["input_ids"] == policy.config.embodied_token_id)
    torch.manual_seed(11)
    with torch.inference_mode():
        actions = policy.sample_actions(inputs).actions
    assert torch.equal(embodied.float().cpu(), f["embodied"]), "embodied tokens"
    assert torch.equal(actions.float().cpu(), f["actions"]), "sampled actions"

    clip = torch.from_numpy(np.random.default_rng(8).integers(0, 256, (8, 3, 256, 256), dtype=np.uint8).copy())
    pixels = processor.preprocess_video(clip.permute(0, 2, 3, 1).contiguous())
    assert torch.equal(pixels, f["video_pixels"]), "video preprocessing"
    print("VLA_JEPA_E_PARITY_PASS")


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ref(out) if mode == "ref" else ours(out)
