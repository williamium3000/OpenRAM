"""`torchrun --nproc-per-node <n> -m openram.trainer <recipe.py> [key=value ...]`

Calls `recipe(**{key: value})` from the recipe file, which returns
`(TrainingArguments, policy, processor, dataset)`, and trains. Values are Python literals, otherwise strings.
"""

from __future__ import annotations

import ast
import faulthandler
import importlib.util
import os
import signal
import sys

import torch
import torch.distributed as dist

from openram.trainer.trainer import train


def _value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def main(argv: list[str]) -> None:
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <rank pid>`: stacks of a hung run
    spec = importlib.util.spec_from_file_location("recipe", argv[0])
    assert spec is not None and spec.loader is not None, argv[0]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kwargs = {k: _value(v) for k, v in (arg.split("=", 1) for arg in argv[1:])}

    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    # No try/finally: destroying the group after a failure blocks on the other ranks, hiding this rank's traceback.
    train(*module.recipe(**kwargs))
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1:])
