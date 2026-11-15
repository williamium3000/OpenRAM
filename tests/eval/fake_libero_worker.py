"""LIBERO env worker for tests: the real `serve` / `LiberoEnv` over a `FakeSim` instead of the simulator."""

import numpy as np

from actionkit.envs import libero
from tests.envs.test_libero import FakeSim

libero.make_sim = lambda suite, task_id, seed: (FakeSim(), f"task {task_id}", np.zeros((50, 1)))

if __name__ == "__main__":
    libero.serve()
