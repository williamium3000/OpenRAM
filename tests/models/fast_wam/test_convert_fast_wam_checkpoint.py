"""Training initialization from the Wan2.2 weights (`init_policy_from_wan`, `resize_like`) on a tiny config (CPU)."""

import math

import pytest
import torch
from safetensors.torch import load_file, save_file

from actionkit.models.fast_wam.convert_fast_wam_checkpoint import init_policy_from_wan, resize_like
from actionkit.models.fast_wam.modeling_fast_wam import FastWAMPolicy
from tests.models.fast_wam.test_modeling_fast_wam import TINY

BF16 = torch.bfloat16


def _ramp(rows: int, cols: int) -> torch.Tensor:
    """src[i, j] = 10 i + j: linear in both indices, so linear interpolation of it is exact."""
    return (10 * torch.arange(rows)[:, None] + torch.arange(cols)[None]).to(BF16)


def test_resize_like_interpolates_each_dim_linearly_with_aligned_corners():
    # A vector (bias, norm weight) is never scaled.
    assert torch.equal(resize_like(torch.arange(4.0).to(BF16), (2,)), torch.tensor([0.0, 3.0]).to(BF16))
    assert torch.equal(resize_like(torch.arange(4.0).to(BF16), (7,)), torch.linspace(0, 3, 7).to(BF16))
    src = _ramp(4, 6)
    assert torch.equal(resize_like(src, (4, 6)), src)
    # Only the first (output) dim shrinks: rows 0 and 3, no scaling.
    assert torch.equal(resize_like(src, (2, 6)), src[[0, 3]])


def test_resize_like_scales_matrices_whose_last_dim_shrinks():
    i, j = torch.arange(2)[:, None], torch.arange(3)[None]
    expected = ((30 * i + 2.5 * j).to(BF16).float() * math.sqrt(6 / 3)).to(BF16)  # rounded to bf16 twice
    assert torch.equal(resize_like(_ramp(4, 6), (2, 3)), expected)
    modulation = _ramp(6, 4)[None]  # [1, 6, 4] -> [1, 6, 2]: scaled too
    expected = ((10 * torch.arange(6)[:, None] + 3.0 * torch.arange(2)).to(BF16).float() * math.sqrt(2)).to(BF16)
    assert torch.equal(resize_like(modulation, (1, 6, 2)), expected[None])


@pytest.fixture
def models_dir(tmp_path):
    torch.manual_seed(1)
    donor = FastWAMPolicy(TINY)  # stand-in for the Wan2.2 files (float32 DiT, as released)
    wan = tmp_path / "Wan-AI/Wan2.2-TI2V-5B"
    conv = tmp_path / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
    wan.mkdir(parents=True)
    conv.mkdir(parents=True)
    video = donor.core.video_expert.state_dict()
    keys = sorted(video)
    for i, part in enumerate((keys[: len(keys) // 2], keys[len(keys) // 2 :])):  # sharded like the release
        save_file({k: video[k] for k in part}, str(wan / f"diffusion_pytorch_model-0000{i + 1}-of-00002.safetensors"))
    save_file(donor.vae.state_dict(), str(conv / "Wan2.2_VAE.safetensors"))
    save_file(donor.text_encoder.state_dict(), str(conv / "models_t5_umt5-xxl-enc-bf16.safetensors"))
    return tmp_path


def test_init_policy_from_wan(models_dir):
    torch.manual_seed(2)
    policy = FastWAMPolicy(TINY)
    random_init = {
        n: p.detach().clone()
        for n, p in policy.named_parameters()
        if n.startswith(("core.action_expert.action_encoder.", "core.action_expert.head.", "core.proprio_encoder."))
    }
    init_policy_from_wan(policy, models_dir)
    torch.manual_seed(1)
    donor = FastWAMPolicy(TINY)

    video = {k: v.to(BF16) for k, v in donor.core.video_expert.state_dict().items()}  # loaded in bf16
    for k, v in policy.core.video_expert.state_dict().items():
        assert torch.equal(v, video[k].float()), k
    action = policy.core.action_expert.state_dict()
    backbone = [k for k in action if not k.startswith(("action_encoder.", "head."))]
    assert "blocks.0.ffn.0.weight" in backbone and "text_embedding.0.weight" in backbone
    for k in backbone:
        assert torch.equal(action[k], resize_like(video[k], action[k].shape).float()), k
    for n, v in random_init.items():  # the reference keeps PyTorch's default init for these
        assert torch.equal(policy.get_parameter(n), v), n
    for module in ("vae", "text_encoder"):
        donor_sd = donor.get_submodule(module).state_dict()
        assert all(torch.equal(v, donor_sd[k]) for k, v in policy.get_submodule(module).state_dict().items())


def test_init_policy_from_wan_rejects_a_missing_weight(models_dir):
    for path in (models_dir / "Wan-AI/Wan2.2-TI2V-5B").glob("*.safetensors"):  # drop a video-only weight
        shard = load_file(str(path))
        if shard.pop("patch_embedding.weight", None) is not None:
            save_file(shard, str(path))
    with pytest.raises(ValueError, match="missing"):
        init_policy_from_wan(FastWAMPolicy(TINY), models_dir)
