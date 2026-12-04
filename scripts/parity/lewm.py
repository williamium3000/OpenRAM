"""LeWM inference parity: our port vs the reference eval recorded by `lewm_ref.py eval` (docs/models/lewm.md "Parity").
Runs in envs/lewm_ref with PYTHONPATH=~/openram/repo (`closed` needs stable-worldmodel; `infer` also runs in the
openram env). All comparisons exact.

  infer <ref.pt> <model_dir>             per recorded plan: our processor on the raw frames / goals vs the reference's
                                         model inputs; our per-env embeddings, the first CEM iteration's rollout and
                                         costs; the CEM plan of all envs from the reference's generator state
  closed <env> <model_dir> <run_dir> [dataset]
                                         our closed-loop eval (openram.eval.lewm) recording every env action and
                                         `terminated` -> <run_dir>/ours.pt
  compare <ref.pt> <ours.pt>             per step and env: actions and `terminated`; per episode: success, and its
                                         actions until it first terminates (after that its success is decided, and
                                         the env auto-resets from unseeded randomness: no run reproduces that part)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from openram.models.auto import AutoPolicy, AutoProcessor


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


def load(model_dir: str):
    return AutoPolicy.from_pretrained(model_dir, device="cuda"), AutoProcessor.from_pretrained(model_dir)


def infer(ref_file: str, model_dir: str) -> None:
    ref = torch.load(ref_file, weights_only=False)
    policy, processor = load(model_dir)
    counts: dict[str, list[int]] = {}

    def check(key: str, ok: bool) -> None:
        counts.setdefault(key, [0, 0])
        counts[key][0] += ok
        counts[key][1] += 1

    firsts = {(f["plan"], f["env"]): f for f in ref["first_iter"]}
    with torch.no_grad():
        for p, plan in enumerate(ref["plans"]):
            samples = [{"observation.images.pixels": torch.from_numpy(x), "condition.goal.images.pixels": torch.from_numpy(g)}
                       for x, g in zip(plan["raw_pixels"], plan["raw_goal"], strict=True)]  # fmt: skip
            inputs = processor(samples, mode="infer")
            check("pixels", torch.equal(inputs["pixels"], plan["pixels"]))
            check("goal", torch.equal(inputs["goal"], plan["goal"]))
            enc = policy.encode_observation({"pixels": plan["pixels"], "goal": plan["goal"]})
            for b in range(len(samples)):
                f = firsts[(p, b)]
                check("emb", torch.equal(enc["emb"][b, 0].cpu(), f["emb"][0]))
                check("goal_emb", torch.equal(enc["goal_emb"][b].cpu(), f["goal_emb"][0]))
                if "candidates" in f:
                    cand = f["candidates"].cuda()
                    pred = policy.rollout(enc["emb"][b : b + 1], cand)
                    check("rollout", torch.equal(pred.cpu(), f["predicted_emb"]))
                    cost = policy.cost(enc["emb"][b : b + 1], enc["goal_emb"][b : b + 1], cand)
                    check("cost_env0", torch.equal(cost.cpu(), f["cost"]))
            g = torch.Generator(device="cuda")
            g.set_state(plan["gen_state"])
            actions = policy.sample_actions(enc, generator=g).actions.cpu()
            ref_actions = plan["actions"].reshape(actions.shape)
            same = [torch.equal(a, r) for a, r in zip(actions, ref_actions, strict=True)]
            check("plan_envs", all(same))
            print(f"plan {p}: {sum(same)}/{len(same)} env plans identical", flush=True)
    print(json.dumps({k: f"{a}/{n}" for k, (a, n) in counts.items()}, indent=1))


def closed(env: str, model_dir: str, run_dir: str, dataset: str | None = None) -> None:
    import stable_worldmodel as swm

    from openram.eval import lewm

    policy, processor = load(model_dir)
    rec: dict = {"actions": [], "terminated": []}
    get_action = lewm.PlanningPolicy.get_action

    def recorded_get_action(self, infos):
        action = get_action(self, infos)
        rec["actions"].append(action.copy())
        return action

    step = swm.World.step

    def recorded_step(self):
        step(self)
        rec["terminated"].append(self.terminateds.copy())

    lewm.PlanningPolicy.get_action = recorded_get_action
    swm.World.step = recorded_step
    seed_resets()
    result = lewm.evaluate(
        policy, processor, env=env, data_dir=os.environ["STABLEWM_HOME"], run_dir=run_dir, dataset_name=dataset
    )
    torch.save(rec | {"result": result}, Path(run_dir) / "ours.pt")
    print(json.dumps({k: result[k] for k in ("success_rate", "episode_successes")}))


def compare(ref_file: str, ours_file: str) -> None:
    ref, ours = torch.load(ref_file, weights_only=False), torch.load(ours_file, weights_only=False)
    steps = min(len(ref["actions"]), len(ours["actions"]))
    first = next((t for t in range(steps) if not np.array_equal(ref["actions"][t], ours["actions"][t])), None)
    env_same = [all(np.array_equal(ref["actions"][t][i], ours["actions"][t][i]) for t in range(steps))
                for i in range(len(ref["actions"][0]))]  # fmt: skip
    term_same = all(np.array_equal(a, b) for a, b in zip(ref["terminated"], ours["terminated"], strict=True))
    terminated = np.stack(ref["terminated"])[:steps]
    ends = [int(np.argmax(terminated[:, i])) + 1 if terminated[:, i].any() else steps for i in range(len(env_same))]
    until_done = [all(np.array_equal(ref["actions"][t][i], ours["actions"][t][i]) for t in range(ends[i]))
                  for i in range(len(env_same))]  # fmt: skip
    succ_ref = np.logical_or.reduce(np.stack(ref["terminated"]))
    succ_ours = np.logical_or.reduce(np.stack(ours["terminated"]))
    print(json.dumps({
        "steps": [len(ref["actions"]), len(ours["actions"])],
        "first_step_with_an_action_difference": first,
        "episodes_with_identical_actions": f"{sum(env_same)}/{len(env_same)}",
        "episodes_identical_until_done": f"{sum(until_done)}/{len(until_done)}",
        "terminated_identical_every_step": term_same,
        "success_rate": [float(succ_ref.mean() * 100), float(succ_ours.mean() * 100)],
        "episodes_with_same_outcome": f"{int((succ_ref == succ_ours).sum())}/{len(succ_ref)}",
    }, indent=1))  # fmt: skip


if __name__ == "__main__":
    {"infer": infer, "closed": closed, "compare": compare}[sys.argv[1]](*sys.argv[2:])
