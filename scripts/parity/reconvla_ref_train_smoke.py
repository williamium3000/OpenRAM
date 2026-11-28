"""ReconVLA reference training smoke, one GPU, no DeepSpeed (reconvla_ref env, PYTHONPATH=<ReconVLA>/reconvla, cwd with
./siglip-so400m-patch14-384). Builds the model as train_vla.train() does from the released pretrain checkpoint (fresh
denoiser, VAE from --mm_pixel_decoder), one CALVIN-format sample through their LazySupervisedDataset + collator (prompt
splice, labels, input / target images), then times forward + backward of a micro-batch of 8 (their per-device batch)
in bf16 with gradient checkpointing. Reports the prompt ids, labels, loss parts, dtypes, time and peak memory.
Usage: python reconvla_ref_train_smoke.py <pretrain_ckpt> <vae_dir> <statistics.yaml> <obs.npz>
"""

import json
import sys
import time
from functools import partial

import numpy as np
import torch
import train_vla
from action_tokenizer import ActionTokenizer, encode_actions, encode_robot_obs
from PIL import Image
from recon import conversation as conversation_lib
from recon.model import ReconQwen2ForCausalLM
from train_vla import DataArguments, DataCollatorForSupervisedDataset, LazySupervisedDataset, ModelArguments

ckpt, vae, stats, obs_path = sys.argv[1:5]
obs = np.load(obs_path, allow_pickle=True)

# One sample in calvin_json.py's format: composite input (static 334x173 over gripper 334x161), target = the same
# composite (the full static image stands in for the gaze crop), 5 x 7 random rel_actions with a +-1 gripper.
S = 334
hs = S * 14 // 27
static, gripper = Image.fromarray(obs["rgb_static"]), Image.fromarray(obs["rgb_gripper"])
img = Image.new("RGB", (S, S))
img.paste(static.resize((S, hs), Image.LANCZOS), (0, 0))
img.paste(gripper.resize((S, S - hs), Image.LANCZOS), (0, hs))
img.save("train_img.jpg")
img.save("train_target.jpg")
rng = np.random.default_rng(0)
actions = rng.uniform(-1, 1, (5, 7))
actions[:, 6] = np.sign(actions[:, 6])
instr = str(obs["instruction"])
item = {
    "id": "smoke",
    "image": "train_img.jpg",
    "image_target": "train_target.jpg",
    "embody": True,
    "conversations": [
        {
            "from": "human",
            "value": instr + "\n<image>\n" + instr + "\n" + " ".join(map(str, obs["robot_obs"].flatten())),
        },
        {"from": "gpt", "value": " ".join(map(str, actions.flatten()))},
    ],
}
with open("train_smoke.json", "w") as f:
    json.dump([item], f)

# As train_vla.train() with finetune.sh's arguments (version qwen_2, bf16, sdpa, gradient checkpointing).
model = ReconQwen2ForCausalLM.from_pretrained(ckpt, attn_implementation="sdpa", torch_dtype=torch.bfloat16)
model.config.use_cache = False
model.enable_input_require_grads()
tokenizer = train_vla.transformers.AutoTokenizer.from_pretrained(
    ckpt, model_max_length=32768, padding_side="right", use_fast=False
)
model.tokenizer = tokenizer
tokenizer.legacy = False
conversation_lib.default_conversation = conversation_lib.conv_templates["qwen_2"]
train_vla.action_to_lang = partial(encode_actions, statistics=None)
train_vla.robot_obs_lang = partial(encode_robot_obs, statistics=stats)
margs = ModelArguments(
    model_name_or_path=ckpt,
    version="qwen_2",
    vision_tower="./siglip-so400m-patch14-384",
    mm_pixel_decoder=vae,
    mm_projector_type="mlp2x_gelu",
    mm_inv_projector_type="denoiser_vit3x",
    mm_vision_select_layer=-2,
    mm_use_im_start_end=False,
    mm_use_im_patch_token=False,
)
model.get_model().initialize_vision_modules(model_args=margs, fsdp=[])
dargs = DataArguments(
    data_path="train_smoke.json",
    lazy_preprocess=True,
    image_folder=".",
    target_image_folder=".",
    action_stat=stats,
    image_aspect_ratio="pad",
)
dargs.image_processor = model.get_vision_tower().image_processor
dargs.is_multimodal = True
dargs.mm_use_im_start_end = False
model.config.image_aspect_ratio = "pad"
model.config.tokenizer_padding_side = "right"
model.config.tokenizer_model_max_length = 32768
model.config.mm_use_im_start_end = False
model.config.reconstruct_image_num = 1
model.config.reconstruct_image = False
model.initialize_vision_tokenizer(margs, tokenizer=tokenizer)
model.config.pad_token_id = tokenizer.pad_token_id

ds = LazySupervisedDataset("train_smoke.json", tokenizer, ActionTokenizer(tokenizer), dargs)
sample = ds[0]
ids, labels = sample["input_ids"].tolist(), sample["labels"].tolist()
print("input ids:", len(ids), ids)
print("labelled ids:", [t for t in labels if t != -100])
print("decoded:", repr(tokenizer.decode([t for t in ids if t >= 0])))
batch = DataCollatorForSupervisedDataset(tokenizer)([sample] * 8)

# DeepSpeed bf16 casts every parameter (incl. the fp32 VAE and the new denoiser) and the Trainer casts float inputs.
model.to("cuda", torch.bfloat16)
model.gradient_checkpointing_enable()
model.train()
batch = {k: v.to("cuda", torch.bfloat16 if v.is_floating_point() else None) for k, v in batch.items()}
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(
    "trainable params:",
    n_train,
    "| denoiser:",
    sum(p.numel() for p in model.get_model().mm_inv_projector.parameters()),
)
times = []
for _ in range(4):
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t = time.time()
    out = model(**batch)
    out.loss.backward()
    torch.cuda.synchronize()
    times.append(time.time() - t)
    print("loss", out.loss.item(), "lm", out.lm_loss.item(), "vm", out.vm_loss.item(), out.loss.dtype)
print(json.dumps({"fwd_bwd_s_per_microbatch8": times, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}))
