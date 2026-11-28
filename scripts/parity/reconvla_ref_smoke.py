"""ReconVLA reference inference smoke (reconvla_ref env, PYTHONPATH=<ReconVLA>/reconvla, cwd containing the
./siglip-so400m-patch14-384 link the checkpoint config points to). Runs the authors' server class (serve/flask_server.py)
on one CALVIN observation, as `/predict` does, and reports the prompt, the spliced proprio tokens, the generated tokens,
the decoded actions, dtypes and latency.
Usage: python reconvla_ref_smoke.py <ckpt_dir> <statistics.yaml> <obs.npz from scripts/calvin_reconvla_ref_eval.sh>
"""

import json
import sys
import time
from argparse import Namespace

import numpy as np
import torch
from PIL import Image
from serve.flask_server import LLMRobotServer

ckpt, stats, obs_path = sys.argv[1:4]
obs = np.load(obs_path, allow_pickle=True)
args = Namespace(
    model_path=ckpt,
    model_base=None,
    temperature=0.0,
    top_p=None,
    num_beams=1,
    max_new_tokens=128,
    action_stat=stats,
    double_instruction=True,
)  # flask_server.py defaults
server = LLMRobotServer(args)
model, tok = server.llm_robot, server.tokenizer
print(
    "dtypes: llm", model.dtype, "vision", model.get_vision_tower().dtype, "| attn", model.config._attn_implementation
)
print("vocab: tokenizer", tok.vocab_size, len(tok), "| lm_head", tuple(model.lm_head.weight.shape))
print("generation_config:", model.generation_config.to_diff_dict())

instruction = str(obs["instruction"])
input_ids, images = server.compose_robot_input(
    Image.fromarray(obs["rgb_static"]),
    Image.fromarray(obs["rgb_gripper"]),
    instruction,
    obs["robot_obs"].tolist(),
    debug=False,
)
ids = input_ids[0].tolist()
print("prompt ids:", len(ids), ids)
print("prompt text:", repr(tok.decode([i for i in ids if i >= 0])))
i_asst = ids.index(35560)
print(
    "spliced proprio ids:",
    ids[i_asst - 15 : i_asst],
    "| token 35560 =",
    repr(tok.decode([35560])),
    "| token 25 =",
    repr(tok.decode([25])),
)
print("image tensor:", tuple(images.shape), images.dtype, float(images.min()), float(images.max()))

times = []
for _ in range(5):
    torch.cuda.synchronize()
    t = time.time()
    out = model.generate(
        input_ids.cuda(),
        images=images.to(dtype=torch.float16, device="cuda"),
        do_sample=False,
        temperature=0.0,
        top_p=None,
        num_beams=1,
        max_new_tokens=128,
        use_cache=True,
        output_attentions=True,
        return_dict_in_generate=True,
    )
    torch.cuda.synchronize()
    times.append(time.time() - t)
seq = out["sequences"][0].tolist()
actions = server.get_action(input_ids, images)
print("generated ids:", len(seq), seq)
print("actions (first 35 = 5 x 7, normalized rel_actions):", np.round(actions[:35].reshape(5, 7), 4).tolist())
print(
    json.dumps({"latency_s": times, "n_generated": len(seq), "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30})
)
