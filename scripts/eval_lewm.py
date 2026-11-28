"""Evaluate a LeWM policy (converted release or trained export) with le-wm's planning protocol (`openram.eval.lewm`).
Runs in the LeWM simulator env (README, "Simulators"), one GPU, from the repository root:
  STABLEWM_HOME=data/lewm PYTHONPATH=. $SIM_PYTHON \\
    scripts/eval_lewm.py <model_dir> <env: pusht | tworoom | reacher | cube> <run_dir>
"""

import json
import os
import sys

from openram.eval.lewm import evaluate
from openram.models.auto import AutoPolicy, AutoProcessor

if __name__ == "__main__":
    model_dir, env, run_dir = sys.argv[1:]
    policy = AutoPolicy.from_pretrained(model_dir, device="cuda")
    processor = AutoProcessor.from_pretrained(model_dir)
    result = evaluate(policy, processor, env=env, data_dir=os.environ["STABLEWM_HOME"], run_dir=run_dir)
    print(json.dumps({k: result[k] for k in ("env", "success_rate", "episode_successes")}))
