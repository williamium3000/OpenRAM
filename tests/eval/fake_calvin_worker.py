"""CALVIN env worker for tests: the real `serve` / `CalvinEnv` over `FakeSim` and `FakeOracle`."""

import numpy as np

from openram.envs import calvin
from tests.envs.test_calvin import FakeOracle, FakeSim

ANNOTATIONS = {t: [f"do {t}"] for t in ("a", "b", "c", "d", "e", "stuck")}
calvin.make_sim = lambda dataset: (FakeSim(), FakeOracle(), ANNOTATIONS)
calvin.env_state = lambda initial_state: (np.zeros(15), np.zeros(24))

if __name__ == "__main__":
    calvin.serve()
