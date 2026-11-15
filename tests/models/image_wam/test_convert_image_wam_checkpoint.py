"""Training initialization from the FLUX.2 weights (`init_policy_from_flux2`, `resize_like`) on a tiny config (CPU)."""

import json
import math

import pytest
import torch
from safetensors.torch import load_file, save_file

from actionkit.models.image_wam.convert_image_wam_checkpoint import (
    DEFAULT_INIT_PREFIXES,
    KLEIN_FILE,
    init_policy_from_flux2,
    resize_like,
)
from actionkit.models.image_wam.modeling_image_wam import ImageWAMPolicy
from tests.models.image_wam.test_modeling_image_wam import TINY

BF16 = torch.bfloat16


def test_resize_like_interpolates_linearly_and_scales_shrunk_inputs():
    src = (10 * torch.arange(4)[:, None] + torch.arange(6)[None]).to(BF16)  # linear: interpolation is exact
    assert torch.equal(resize_like(src, (4, 6)), src)
    assert torch.equal(resize_like(src, (2, 6)), src[[0, 3]])  # output dim only: not scaled
    i, j = torch.arange(2)[:, None], torch.arange(3)[None]
    expected = ((30 * i + 2.5 * j).to(BF16).float() * math.sqrt(6 / 3)).to(BF16)  # rounded to bf16 twice
    assert torch.equal(resize_like(src, (2, 3)), expected)
    assert torch.equal(resize_like(torch.arange(4.0).to(BF16), (2,)), torch.tensor([0.0, 3.0]).to(BF16))


@pytest.fixture
def models_dir(tmp_path):
    torch.manual_seed(1)
    donor = ImageWAMPolicy(TINY)  # stand-in for the FLUX.2 klein (bf16), FLUX.2 AE and Qwen3 files
    klein = tmp_path / KLEIN_FILE
    klein.parent.mkdir(parents=True)
    save_file({k: v.to(BF16) for k, v in donor.core.video_expert.state_dict().items()}, str(klein))
    (tmp_path / "black-forest-labs/FLUX.2-dev").mkdir(parents=True)
    save_file(donor.ae.state_dict(), str(tmp_path / "black-forest-labs/FLUX.2-dev/ae.safetensors"))
    qwen = tmp_path / "Qwen/Qwen3-4B"
    qwen.mkdir(parents=True)
    text = {f"model.{k}": v for k, v in donor.text_encoder.state_dict().items()}
    save_file(text | {"model.norm.weight": torch.ones(TINY.text_encoder.hidden_size)}, str(qwen / "model.safetensors"))
    (qwen / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(text, "model.safetensors")})
    )
    return tmp_path


def test_init_policy_from_flux2(models_dir):
    torch.manual_seed(2)
    policy = ImageWAMPolicy(TINY)
    random_init = {n: p.detach().clone() for n, p in policy.named_parameters() if n.startswith(DEFAULT_INIT_PREFIXES)}
    init_policy_from_flux2(policy, models_dir)
    torch.manual_seed(1)
    donor = ImageWAMPolicy(TINY)

    video = {k: v.to(BF16) for k, v in donor.core.video_expert.state_dict().items()}
    for k, v in policy.core.video_expert.state_dict().items():
        assert torch.equal(v, video[k].float()), k
    action = policy.core.action_expert.state_dict()
    backbone = [k for k in action if not k.startswith(("action_encoder.", "head."))]
    assert {"time_in.out_layer.weight", "double_blocks.0.img_mlp.0.weight", "single_blocks.1.linear2.weight"} <= set(
        backbone
    )
    for k in backbone:  # every other action-expert tensor is the same-named FLUX.2 tensor, resized
        assert torch.equal(action[k], resize_like(video[k], action[k].shape).float()), k
    for n, v in random_init.items():  # the reference keeps PyTorch's default init for these
        assert torch.equal(policy.get_parameter(n), v), n
    for module in ("ae", "text_encoder"):
        donor_sd = donor.get_submodule(module).state_dict()
        assert all(torch.equal(v, donor_sd[k]) for k, v in policy.get_submodule(module).state_dict().items())


def test_init_policy_from_flux2_rejects_a_missing_weight(models_dir):
    klein = load_file(str(models_dir / KLEIN_FILE))
    del klein["img_in.weight"]
    save_file(klein, str(models_dir / KLEIN_FILE))
    with pytest.raises(ValueError, match="missing"):
        init_policy_from_flux2(ImageWAMPolicy(TINY), models_dir)
