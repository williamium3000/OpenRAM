"""VLA-0 inference parity: our port (`openram.models.vla0`) vs the reference fixtures of `vla0_ref_dump.py --full`.

Per recorded policy call (the episode's raw renders and instruction as a canonical sample, as `openram.envs.libero`
delivers them: flipped, 256x256): (1) processor: input ids, pixel_values; (2) network + decoding on the reference's own
input ids / pixel_values: the float32 last-position logits and the post-penalty scores of every decoding step (sha1),
the generated ids, the parsed chunk; (3) open loop: the episode's calls in order through the stateful policy
(ensembling) and the processor's gripper binarization -> the executed env action, vs the one the reference sent. All
comparisons are exact. Run in the openram env, one GPU:
  CUDA_VISIBLE_DEVICES=0 python scripts/parity/vla0.py ~/openram/runs/vla0_fix/ref/*.pt
"""

import hashlib
import json
import os
import sys

import numpy as np
import torch

from openram.models.vla0 import modeling_vla0
from openram.models.vla0.convert_vla0_checkpoint import load_policy, load_processor

PATH = os.path.expanduser("~/openram/models/ankgoyal/vla0-libero/model_last")


def sha(t: torch.Tensor) -> str:
    return hashlib.sha1(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    policy = load_policy(PATH).to("cuda")
    processor = load_processor(PATH)
    rec: dict = {"logits": [], "scores": []}
    policy.lm_head.register_forward_hook(lambda m, i, o: rec["logits"].append(sha(o[:, -1].float())))
    penalty = modeling_vla0.repetition_penalty

    def recorded_penalty(input_ids, scores, p):
        out = penalty(input_ids, scores, p)
        rec["scores"].append(sha(out))
        return out

    modeling_vla0.repetition_penalty = recorded_penalty
    keys = ["input_ids", "pixel_values", "logits", "scores", "ids", "chunk", "env_action"]
    counts = dict.fromkeys(["calls", *keys], 0)
    first: dict = {}
    for f in sys.argv[1:]:
        ep = torch.load(f, weights_only=False)
        if "agentview" not in ep["calls"][0]:
            continue
        chunks: list = []  # the ensembling state of this episode
        for k, c in enumerate(ep["calls"]):
            sample = {
                "observation.images.image": torch.from_numpy(np.ascontiguousarray(c["agentview"][::-1, ::-1]))[None],
                "observation.images.wrist_image": torch.from_numpy(np.ascontiguousarray(c["wrist"][::-1, ::-1]))[None],
                "task": ep["instruction"],
            }
            ours = processor([sample], mode="infer")
            rec["logits"].clear(), rec["scores"].clear()
            ids = policy.generate(c["input_ids"].cuda(), c["pixel_values"].cuda(), c["image_grid_thw"].cuda()).cpu()
            chunk = modeling_vla0.parse_action_text(policy.text(ids), policy.config)
            ensembled, chunks = policy.ensemble(chunks, chunk)
            action = processor.postprocess_actions(ensembled[None, :1], [sample])[0, 0]
            checks = {
                "input_ids": torch.equal(ours["input_ids"], c["input_ids"]),
                "pixel_values": sha(ours["pixel_values"]) == c["pixel_values_sha"],
                "logits": rec["logits"][: len(c["logits_sha"])] == c["logits_sha"],
                "scores": rec["scores"][: len(c["scores_sha"])] == c["scores_sha"],
                "ids": torch.equal(ids, c["generated_ids"]),
                "chunk": torch.equal(chunk, c["out_ori_act"]),
                "env_action": torch.equal(action, torch.tensor(ep["env_actions"][10 + k], dtype=torch.float32)),
            }
            counts["calls"] += 1
            for key, ok in checks.items():
                counts[key] += ok
                if not ok and key not in first:
                    first[key] = {"file": os.path.basename(f), "call": k}
                    if key in ("logits", "scores"):
                        a, b = rec[key], c[f"{key}_sha"]
                        first[key]["step"] = next(
                            (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None
                        )
    print(json.dumps({"identical": counts, "first_diff": first}, indent=1))


if __name__ == "__main__":
    main()
