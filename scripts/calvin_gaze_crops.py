"""ReconVLA gaze boxes for a CALVIN split, deterministically.

The selection is the authors' (ReconVLA @047ccd9 reconvla/scripts/helper/main_worker.py and stack_process.py,
imported from their checkout), the execution ours: their YOLOv8 detector (`best.pt`) in float32 with cuDNN in
deterministic mode on fixed batches of unique frames in frame order (theirs: fp16, cudnn.benchmark, batches of 16 per
window, descending), and boxes are stored instead of cv2 JPEG crops. Per language window `i` (task `t`):
- `stack_block`: their projection of the block poses (stack_process.process_task_folder), on BGR frames as theirs.
- `unstack_block`: no boxes (their crops are hand-made; frames without a crop are dropped).
- other tasks: the target class from (task, gripper state = actions[-1]) (`select_obj`), the highest-confidence box
  of that class, else the full image; `push_into_drawer` with an open gripper takes the block nearest the gripper in
  the window's last frame, and crops that block's last-frame box, as theirs.
Writes `<out>`: {"<i>": {"<frame>": [x1, y1, x2, y2]}}. Runs from the repository root in an env with ReconVLA's
helper dependencies (ultralytics, pybullet):
  CUDA_VISIBLE_DEVICES=0 python scripts/calvin_gaze_crops.py <split_dir> <out.json> [--windows i ...]
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

HELPER = Path("third_party/ReconVLA/reconvla/scripts/helper")  # a ReconVLA checkout at 047ccd9
sys.path.insert(0, str(HELPER))
from main_worker import filter_highest_confidence_boxes, select_obj  # noqa: E402
from stack_process import count_color_pixels, height, project, projectionMatrix, viewMatrix, width  # noqa: E402
from ultralytics import YOLO  # noqa: E402

BLOCKS = {"red block": (6, 9), "blue block": (12, 15), "pink block": (18, 21)}  # scene_obs slices


def npz(split: Path, f: int):
    return np.load(split / f"episode_{f:07d}.npz", allow_pickle=True)


def bgr(split: Path, f: int) -> np.ndarray:
    return np.ascontiguousarray(npz(split, f)["rgb_static"][..., ::-1])  # = cv2.imread of their PNG


def clamp(box, w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = box.astype(int)
    return [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]


def yolo_boxes(task, frames, last, dets, split) -> dict[int, list[int]]:
    """main_worker.process_folder / _process_batch, from per-frame detections {frame: (boxes, confs, classes)}."""
    h, w = 200, 200
    full = [0, 0, w, h]
    out = {}
    for f in frames:
        target = select_obj(task, npz(split, f)["actions"][-1])
        if target is None:
            raise ValueError(f"{task}: no target class")  # theirs: the window gets no crops
        boxes, _, classes = dets[f]
        if target != 99:
            hit = [b for b, c in zip(boxes, classes, strict=True) if c == target]
            box = clamp(hit[0], w, h) if hit else full
            out[f] = box if box[0] < box[2] and box[1] < box[3] else full
            continue
        # push_into_drawer, open gripper: the block nearest the gripper, both from the last frame's detections; the
        # crop is that block's last-frame box (theirs reassigns `boxes` to the last frame's before cropping)
        if 9 not in classes:  # theirs checks the current frame's gripper first, also when it then uses the last frame
            out[f] = full
            continue
        lb, _, lc = dets[last] if f != last else (boxes, None, classes)
        grip = [b for b, c in zip(lb, lc, strict=True) if c == 9]
        cands = [(b, c) for b, c in zip(lb, lc, strict=True) if c in (1, 2, 6)]
        if not grip or not cands:
            out[f] = full
            continue
        gx, gy = (grip[0][0] + grip[0][2]) / 2, (grip[0][1] + grip[0][3]) / 2
        best = min(cands, key=lambda bc: ((bc[0][0] + bc[0][2]) / 2 - gx) ** 2 + ((bc[0][1] + bc[0][3]) / 2 - gy) ** 2)
        box = clamp(best[0], w, h)
        out[f] = box if box[2] > box[0] and box[3] > box[1] else full
    return out


def stack_boxes(frames, split) -> dict[int, list[int]]:
    """stack_process.process_task_folder: target = the higher of the two blocks closest in the image at frame
    max - 3, named by a color count on a 2x2 patch; per frame, the 32x32 window around the projected block with most
    target-color pixels (>= 5), else around the target block itself. Images in BGR, as theirs."""
    ref = max(frames) - 3
    scene = npz(split, ref)["scene_obs"]
    img = bgr(split, ref)
    names = list(BLOCKS)
    uv = np.array([project(np.array([*scene[slice(*BLOCKS[n])], 1]), viewMatrix, projectionMatrix, width, height)
                   for n in names])  # fmt: skip
    i, j = min(combinations(range(3), 2), key=lambda p: np.linalg.norm(uv[p[0]] - uv[p[1]]))

    def patch(center):
        x, y = int(center[0]), int(center[1])
        return img[max(0, y - 1) : min(img.shape[0], y + 1), max(0, x - 1) : min(img.shape[1], x + 1)]

    color = [
        max({n: count_color_pixels(patch(uv[k]), n) for n in names}.items(), key=lambda x: x[1])[0] for k in (i, j)
    ]
    zi, zj = scene[slice(*BLOCKS[names[i]])][2], scene[slice(*BLOCKS[names[j]])][2]
    target = color[0] if zi > zj else color[1]
    out = {}
    for f in frames:
        scene, frame = npz(split, f)["scene_obs"], bgr(split, f)
        coords, counts = [], []
        for n in names:
            u, v = project(np.array([*scene[slice(*BLOCKS[n])], 1]), viewMatrix, projectionMatrix, width, height)
            box = [max(u - 16, 0), max(v - 16, 0), min(u + 16, frame.shape[1]), min(v + 16, frame.shape[0])]
            coords.append([int(b) for b in box])
            counts.append(count_color_pixels(frame[box[1] : box[3], box[0] : box[2]], target))
        k = int(np.argmax(counts))
        out[f] = coords[k] if counts[k] >= 5 else coords[names.index(target)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--windows", type=int, nargs="+", help="a subset of the language windows (default: all)")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    ann = np.load(args.split / "lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()
    windows = [(i, ann["language"]["task"][i], tuple(ann["info"]["indx"][i])) for i in range(len(ann["info"]["indx"]))]
    if args.windows:
        windows = [windows[i] for i in args.windows]
    yolo_windows = [w for w in windows if w[1] not in ("stack_block", "unstack_block")]
    frames = sorted({f for _, _, (s, e) in yolo_windows for f in range(s, e + 1)})
    model = YOLO(str(HELPER / "best.pt")).to("cuda")
    dets = {}
    for k in range(0, len(frames), args.batch):
        batch = frames[k : k + args.batch]
        for f, r in zip(batch, model([bgr(args.split, f) for f in batch], conf=0, verbose=False), strict=True):
            dets[f] = filter_highest_confidence_boxes(r)
        print(f"detected {k + len(batch)} / {len(frames)} frames", flush=True)
    result = {}
    for i, task, (s, e) in windows:
        if task == "unstack_block":
            continue
        boxes = (
            stack_boxes(range(s, e + 1), args.split)
            if task == "stack_block"
            else yolo_boxes(task, range(s, e + 1), e, dets, args.split)
        )
        result[str(i)] = {str(f): [int(v) for v in b] for f, b in boxes.items()}
    args.out.write_text(json.dumps(result))
    print(f"CROPS_DONE {len(result)} windows")


if __name__ == "__main__":
    main()
