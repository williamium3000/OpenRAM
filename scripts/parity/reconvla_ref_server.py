"""Reference ReconVLA `/predict` server that records every call (inference fixtures + closed-loop reference trace).

Serves exactly what `serve/flask_server.py` (OpenHelix-Team/ReconVLA @047ccd9) serves: its `LLMRobotServer` with the
script's default arguments and the body of its `predict` route (copied). Each call is saved to `<out>/<i>.pt`: the raw
request (images, instruction, float64 `robot_obs`), `input_ids` (with the -200 image slot), `pixel_values` (float32,
before the server's fp16 cast), the generated ids and the float64 actions returned. The first `--detail` calls also
keep the vision features (layer -2), the projector output, the embedded prompt and every step's logits and processed
scores, from a second `generate` with `output_logits / output_scores` (asserted to give the same ids).
Run in the reconvla_ref env, PYTHONPATH=<ReconVLA>/reconvla, cwd with ./siglip-so400m-patch14-384:
  python reconvla_ref_server.py --model-path <ckpt> --action_stat <statistics.yaml> --port P --out DIR --detail 20
"""

import argparse
import json
import os
from argparse import Namespace

import numpy as np
import torch
from flask import Flask, jsonify, request
from PIL import Image
from serve.flask_server import LLMRobotServer

ap = argparse.ArgumentParser()
ap.add_argument("--model-path", required=True)
ap.add_argument("--action_stat", required=True)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--detail", type=int, default=20)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

server = LLMRobotServer(Namespace(model_path=args.model_path, model_base=None, temperature=0.0, top_p=None, num_beams=1,
                                  max_new_tokens=128, action_stat=args.action_stat, double_instruction=True))  # fmt: skip
model = server.llm_robot
captured = {}
prepare = model.prepare_inputs_labels_for_multimodal


def prepare_and_capture(*a, **k):
    out = prepare(*a, **k)
    if out[4] is not None:  # the prefill (decode steps pass ids without images)
        captured.setdefault("inputs_embeds", out[4])
    return out


model.prepare_inputs_labels_for_multimodal = prepare_and_capture
model.get_vision_tower().register_forward_hook(lambda m, i, o: captured.__setitem__("vision", o))
model.get_model().mm_projector.register_forward_hook(lambda m, i, o: captured.__setitem__("projector", o))
calls = [0]
app = Flask(__name__)


@app.route("/predict", methods=["POST"])
def predict():
    # Copied from serve/flask_server.py `predict`
    img_static = np.frombuffer(request.files["img_static"].read(), dtype=np.uint8)
    img_static = img_static.reshape((200, 200, 3))
    img_gripper = np.frombuffer(request.files["img_gripper"].read(), dtype=np.uint8)
    img_gripper = img_gripper.reshape((84, 84, 3))
    content = json.loads(request.files["json"].read())
    instruction = content["instruction"]
    robot_obs = content["robot_obs"]
    input_ids, images = server.compose_robot_input(Image.fromarray(img_static), Image.fromarray(img_gripper),
                                                   instruction, robot_obs)  # fmt: skip
    action = server.get_action(input_ids, images)
    # End of the copy; recording only below.
    rec = {
        "static": torch.from_numpy(img_static.copy()), "gripper": torch.from_numpy(img_gripper.copy()),
        "instruction": instruction, "robot_obs": torch.tensor(robot_obs, dtype=torch.float64),
        "input_ids": input_ids[0].clone(), "pixel_values": images[0].clone(),
        "actions": torch.from_numpy(np.asarray(action, dtype=np.float64)),
    }  # fmt: skip
    if calls[0] < args.detail:
        captured.clear()
        with torch.inference_mode():
            out = model.generate(input_ids.cuda(), images=images.to(dtype=torch.float16, device="cuda"),
                                 do_sample=False, temperature=0.0, top_p=None, num_beams=1, max_new_tokens=128,
                                 use_cache=True, output_attentions=True, return_dict_in_generate=True,
                                 output_logits=True, output_scores=True)  # fmt: skip
        seq = out["sequences"][0].cpu()
        decoded = np.array([server.action_tokenizer.decode_token_ids_to_actions(e) for e in seq.tolist()[:-1]])
        assert np.array_equal(decoded, np.asarray(action)), "output_logits / output_scores changed the generation"
        rec |= {
            "sequence": seq, "vision": captured["vision"][0].cpu(), "projector": captured["projector"][0].cpu(),
            "inputs_embeds": captured["inputs_embeds"][0].cpu(),
            "logits": torch.cat(out["logits"]).cpu(), "scores": torch.cat(out["scores"]).cpu(),
        }  # fmt: skip
    torch.save(rec, f"{args.out}/{calls[0]:06d}.pt")
    calls[0] += 1
    return jsonify(action.tolist())


app.run(host="127.0.0.1", port=args.port)
