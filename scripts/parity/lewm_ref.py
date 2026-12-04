"""LeWM reference side (runs in envs/lewm_ref, le-wm @bf04d3e8 on the path; docs/models/lewm.md "Parity").

  convert <hf_model_dir> <out_base>    the README's conversion: le-wm's JEPA from config.json + weights.pt, saved as the
                                       `<out_base>_object.ckpt` eval.py loads
  eval <env> <out_base> <run_dir> [dataset]
                                       le-wm's own eval.py (hydra, config/eval/<env>.yaml, policy=<out_base>,
                                       `eval.dataset_name=<dataset>` if given), with
                                       recording hooks -> <run_dir>/ref.pt: per plan the raw uint8 frames / goals, the
                                       transformed model inputs, the solver's CUDA generator state and planned actions;
                                       per env the first CEM iteration's embeddings and costs (env 0: candidates and
                                       predicted rollout too); every env action sent and `terminated` per step
Run from a scratch dir (hydra writes outputs/ there), with STABLEWM_HOME=~/openram/data/lewm, e.g.
  cd ~/openram/runs/lewm_ref_eval && STABLEWM_HOME=~/openram/data/lewm MUJOCO_GL=egl \\
    ~/openram/envs/lewm_ref/bin/python ~/openram/repo/scripts/parity/lewm_ref.py eval pusht <base> .
"""

import json
import os
import runpy
import sys
from pathlib import Path

import torch


def seed_resets() -> None:
    """RESET_SEED=<s>: reset env i with seed s + i instead of None (the dataset has no seeds). Unseeded (the reference),
    the envs' renders after identical actions differ from run to run for some episodes, so the reference does not
    reproduce itself (docs/models/lewm.md, "Parity"); the harness seeds both sides the same way."""
    import stable_worldmodel as swm

    if "RESET_SEED" not in os.environ:
        return
    reset = swm.World.reset

    def seeded_reset(self, seed=None, options=None):
        base = int(os.environ["RESET_SEED"])
        return reset(self, seed=[base + i for i in range(self.num_envs)] if seed is None else seed, options=options)

    swm.World.reset = seeded_reset


def convert(hf_dir: str, out_base: str) -> None:
    # Copied from le-wm README.md ("From the Hugging Face mirror"), MIT
    import stable_pretraining as spt
    from jepa import JEPA
    from module import MLP, ARPredictor, Embedder

    src = Path(hf_dir)
    cfg = json.loads((src / "config.json").read_text())
    encoder = spt.backbone.utils.vit_hf(
        cfg["encoder"]["size"], patch_size=cfg["encoder"]["patch_size"], image_size=cfg["encoder"]["image_size"],
        pretrained=False, use_mask_token=False,
    )  # fmt: skip

    def mlp(k):
        return MLP(input_dim=cfg[k]["input_dim"], output_dim=cfg[k]["output_dim"], hidden_dim=cfg[k]["hidden_dim"],
                   norm_fn=torch.nn.BatchNorm1d)  # fmt: skip

    predictor = {k: v for k, v in cfg["predictor"].items() if k != "_target_"}
    action_encoder = {k: v for k, v in cfg["action_encoder"].items() if k != "_target_"}
    model = JEPA(encoder=encoder, predictor=ARPredictor(**predictor), action_encoder=Embedder(**action_encoder),
                 projector=mlp("projector"), pred_proj=mlp("pred_proj"))  # fmt: skip
    model.load_state_dict(torch.load(src / "weights.pt", map_location="cpu", weights_only=False), strict=True)
    print("attn implementation:", encoder.config._attn_implementation)
    Path(out_base).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, f"{out_base}_object.ckpt")


def eval_(env: str, out_base: str, run_dir: str, dataset: str | None = None) -> None:
    import jepa
    import stable_worldmodel as swm
    from jepa import JEPA

    cpu = lambda t: t.detach().cpu().clone()  # noqa: E731
    rec: dict = {"plans": [], "first_iter": [], "actions": [], "terminated": []}
    calls = {"n": 0}

    policy_get_action = swm.policy.WorldModelPolicy.get_action

    def get_action(self, info_dict, **kw):
        if len(self._action_buffer) == 0:
            rec["plans"].append({"raw_pixels": info_dict["pixels"].copy(), "raw_goal": info_dict["goal"].copy()})
        action = policy_get_action(self, info_dict, **kw)
        rec["actions"].append(action.copy())
        return action

    solve = swm.solver.cem.CEMSolver.solve

    def recorded_solve(self, info_dict, init_action=None):
        plan = rec["plans"][-1]
        plan |= {"gen_state": self.torch_gen.get_state(), "pixels": cpu(info_dict["pixels"]),
                 "goal": cpu(info_dict["goal"])}  # fmt: skip
        calls["n"] = 0
        out = solve(self, info_dict, init_action)
        plan["actions"] = cpu(out["actions"])
        return out

    get_cost = JEPA.get_cost

    def recorded_get_cost(self, info_dict, action_candidates):
        k = calls["n"]
        calls["n"] += 1
        cost = get_cost(self, info_dict, action_candidates)
        if k % 30 == 0:  # first CEM iteration of an env (n_steps 30)
            first = {"plan": len(rec["plans"]) - 1, "env": k // 30, "emb": cpu(info_dict["emb"][0, 0]),
                     "goal_emb": cpu(info_dict["goal_emb"]), "cost": cpu(cost)}  # fmt: skip
            if k == 0:
                first |= {"candidates": cpu(action_candidates), "predicted_emb": cpu(info_dict["predicted_emb"])}
            rec["first_iter"].append(first)
        return cost

    step = swm.World.step

    def recorded_step(self):
        step(self)
        rec["terminated"].append(self.terminateds.copy())

    swm.policy.WorldModelPolicy.get_action = get_action
    swm.solver.cem.CEMSolver.solve = recorded_solve
    JEPA.get_cost = recorded_get_cost
    swm.World.step = recorded_step
    seed_resets()
    sys.argv = [sys.argv[0], f"--config-name={env}.yaml", f"policy={out_base}", f"hydra.run.dir={run_dir}/hydra"]
    sys.argv += [f"eval.dataset_name={dataset}"] if dataset else []
    try:
        runpy.run_path(str(Path(jepa.__file__).parent / "eval.py"), run_name="__main__")  # hydra: as a script
    finally:
        torch.save(rec, Path(run_dir) / "ref.pt")


def train(data: str, steps: str, run_dir: str) -> None:
    """le-wm's own train.py (hydra, config/train/lewm.yaml, data=<data>, wandb off) stopped after `steps` optimizer
    steps (the schedule still spans the configured epochs), recording -> <run_dir>/ref_train.pt: the initial weights
    and BatchNorm buffers, the training subset's indices and the sampled positions, and per step the CUDA RNG state
    before the forward, the batch (sha1 of pixels / action), the losses, every gradient before clipping, the LR used
    and every parameter / buffer after the step. DETERMINISTIC=1: torch's deterministic algorithms; REF_INIT=<an earlier
    ref_train.pt>: start from its init and CUDA RNG state."""
    import hashlib

    import jepa
    import lightning as pl
    import stable_pretraining as spt

    if os.environ.get("DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True)
    cpu = lambda t: t.detach().cpu().clone()  # noqa: E731
    sha = lambda t: hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()  # noqa: E731
    n_steps = int(steps)
    rec: dict = {"steps": [], "positions": []}

    sampler_iter = torch.utils.data.RandomSampler.__iter__

    def recorded_sampler_iter(self):
        for i in sampler_iter(self):
            if len(rec["positions"]) < n_steps * 128 and getattr(self.data_source, "indices", None) is not None:
                rec["positions"].append(i)
                rec.setdefault("subset_indices", list(self.data_source.indices))
            yield i

    training_step = spt.Module.training_step

    def recorded_training_step(self, batch, batch_idx):
        if not rec["steps"]:
            if os.environ.get("REF_INIT"):  # a repeat run: the first run's init and RNG state (le-wm seeds neither)
                first = torch.load(os.environ["REF_INIT"], weights_only=False)
                self.model.load_state_dict(first["init"])
                torch.cuda.set_rng_state(first["steps"][0]["cuda_rng"])
            rec["init"] = {k: cpu(v) for k, v in self.model.state_dict().items()}
        opt = self.optimizers()
        # the action as the model consumes it: lejepa_forward's nan_to_num (episode-end padding is NaN in the data)
        step = {"cuda_rng": torch.cuda.get_rng_state(), "pixels": sha(batch["pixels"]),
                "action": sha(torch.nan_to_num(batch["action"], 0.0)), "lr": opt.param_groups[0]["lr"]}  # fmt: skip
        self._rec_step = step
        state = training_step(self, batch, batch_idx)
        step |= {k: cpu(state[k]) for k in ("loss", "pred_loss", "sigreg_loss")}
        step["after"] = {k: cpu(v) for k, v in self.model.state_dict().items()}
        rec["steps"].append(step)
        if len(rec["steps"]) == n_steps:
            torch.save(rec, Path(run_dir) / "ref_train.pt")
            self.trainer.should_stop = True
            raise SystemExit(0)
        return state

    def after_manual_backward(self):
        self._rec_step["grads"] = {n: cpu(p.grad) for n, p in self.model.named_parameters()}

    torch.utils.data.RandomSampler.__iter__ = recorded_sampler_iter
    spt.Module.training_step = recorded_training_step
    spt.Module.after_manual_backward = after_manual_backward
    assert pl.__version__
    sys.argv = [sys.argv[0], f"data={data}", "wandb.enabled=False", f"subdir={run_dir}/lewm_run",
                f"hydra.run.dir={run_dir}/hydra"]  # fmt: skip
    runpy.run_path(str(Path(jepa.__file__).parent / "train.py"), run_name="__main__")  # hydra: as a script


if __name__ == "__main__":
    {"convert": convert, "eval": eval_, "train": train}[sys.argv[1]](*sys.argv[2:])
