"""Module-level bit parity for the VLA-JEPA port, reference vs ours in two processes (the reference env is py3.10,
openram needs 3.11+). On the JEPA server:

    source ~/openram/env.sh vlajepa_ref && PYTHONPATH=$HOME/openram/third_party/jepa/VLA-JEPA \\
        python scripts/parity/vla_jepa_modules.py ref ~/openram/runs/vlajepa_modules
    source ~/openram/env.sh && PYTHONPATH=. \\
        python scripts/parity/vla_jepa_modules.py ours ~/openram/runs/vlajepa_modules

`ref` builds the reference world model (real dims) and action head (the LIBERO config) on random weights and saves
state dicts, inputs and outputs (fp32 and bf16-autocast forward; the head's seeded loss and Euler sample; the world
model's backward: input and parameter gradients). `ours` loads the same weights into our modules, repeats every
computation and demands bit equality."""

import sys
from pathlib import Path

import torch

HEAD = dict(context_dim=2048, action_dim=7, chunk=7, state_dim=8)


def ref(out: Path) -> None:
    from omegaconf import OmegaConf
    from starVLA.model.modules.action_model.GR00T_ActionHeader import FlowmatchingActionHead
    from starVLA.model.modules.world_model.vj2_predictor import VisionTransformerPredictorAC

    torch.manual_seed(0)
    wm = VisionTransformerPredictorAC(num_frames=4, img_size=((256, 256)), tubelet_size=1, depth=12, num_heads=8,
                                      embed_dim=2048, action_embed_dim=2048, num_add_tokens=8).cuda()  # fmt: skip
    head_config = OmegaConf.create({"framework": {"action_model": {
        "action_model_type": "DiT-B", "hidden_size": 1024, "action_dim": 7, "state_dim": 8,
        "future_action_window_size": 6, "action_horizon": 7, "num_inference_timesteps": 4,
        "num_target_vision_tokens": 32, "add_pos_embed": True, "max_seq_len": 1024,
        "noise_beta_alpha": 1.5, "noise_beta_beta": 1.0, "noise_s": 0.999, "num_timestep_buckets": 1000,
        "diffusion_model_cfg": {"cross_attention_dim": 2048, "dropout": 0.2, "final_dropout": True,
                                "interleave_self_attention": True, "norm_type": "ada_norm", "num_layers": 16,
                                "output_dim": 1024, "positional_embeddings": None},
    }}})  # fmt: skip
    head = FlowmatchingActionHead(head_config).cuda().eval()

    torch.manual_seed(1)
    x = torch.randn(2, 3 * 256, 2048, device="cuda", requires_grad=True)
    actions = torch.randn(2, 3 * 8, 2048, device="cuda", requires_grad=True)
    with torch.no_grad():
        wm_fp32 = wm(x, actions)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        wm_bf16 = wm(x, actions)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        wm(x, actions).float().square().mean().backward()

    embodied, state = torch.randn(2, 32, 2048, device="cuda"), torch.randn(2, 1, 8, device="cuda")
    chunk = torch.randn(2, 7, 7, device="cuda")
    torch.manual_seed(2)
    with torch.no_grad():
        loss = head(embodied, chunk, state)
    torch.manual_seed(3)
    with torch.no_grad():
        sampled = head.predict_action(embodied, state)

    torch.save({
        "wm_state": wm.state_dict(), "head_state": head.state_dict(),
        "x": x.detach(), "actions": actions.detach(), "wm_fp32": wm_fp32, "wm_bf16": wm_bf16,
        "x_grad": x.grad, "actions_grad": actions.grad,
        "wm_grads": {n: p.grad for n, p in wm.named_parameters() if p.grad is not None},
        "embodied": embodied, "state": state, "chunk": chunk, "loss": loss, "sampled": sampled,
    }, out / "fixtures.pt")  # fmt: skip
    print("REF_WRITTEN")


def ours(out: Path) -> None:
    from openram.models.starvla.configuration_starvla import GR00THeadConfig
    from openram.models.vla_jepa import WorldModel, WorldModelConfig
    from openram.models.vla_jepa.modeling_vla_jepa import ActionHead

    f = torch.load(out / "fixtures.pt", map_location="cuda", weights_only=True)
    wm = WorldModel(WorldModelConfig()).cuda()
    wm.load_state_dict(f["wm_state"])
    head = ActionHead(GR00THeadConfig(), **HEAD).cuda().eval()
    head.load_state_dict(f["head_state"])

    x = f["x"].requires_grad_()
    actions = f["actions"].requires_grad_()
    with torch.no_grad():
        assert torch.equal(wm(x, actions), f["wm_fp32"]), "world model fp32 forward"
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(wm(x, actions), f["wm_bf16"]), "world model bf16 forward"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        wm(x, actions).float().square().mean().backward()
    assert x.grad is not None and torch.equal(x.grad, f["x_grad"]), "world model x grad"
    assert actions.grad is not None and torch.equal(actions.grad, f["actions_grad"]), "world model actions grad"
    for n, p in wm.named_parameters():
        if p.grad is not None:
            assert torch.equal(p.grad, f["wm_grads"][n]), f"world model grad {n}"

    torch.manual_seed(2)
    with torch.no_grad():
        loss = head.loss((f["embodied"], f["state"]), f["chunk"])
    assert torch.equal(loss, f["loss"]), "head loss"
    torch.manual_seed(3)
    with torch.no_grad():
        sampled = head.sample((f["embodied"], f["state"]), generator=None)
    assert torch.equal(sampled, f["sampled"]), "head sample"
    print("VLA_JEPA_MODULES_PARITY_PASS")


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ref(out) if mode == "ref" else ours(out)
