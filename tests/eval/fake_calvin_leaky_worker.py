"""CALVIN env worker for tests whose `reset` does not restore everything, as CALVIN's: after a sim's first chain its
steps move half as far."""

import numpy as np

from openram.envs import calvin
from tests.envs.test_calvin import FakeOracle, FakeSim
from tests.eval.fake_calvin_worker import ANNOTATIONS


class LeakySim(FakeSim):
    def __init__(self):
        super().__init__()
        self.resets = 0

    def reset(self, robot_obs, scene_obs):
        super().reset(robot_obs, scene_obs)
        self.resets += 1

    def step(self, action):
        return super().step(action * (1.0 if self.resets == 1 else 0.5))


calvin.make_sim = lambda dataset: (LeakySim(), FakeOracle(), ANNOTATIONS)
calvin.env_state = lambda initial_state: (np.zeros(15), np.zeros(24))

if __name__ == "__main__":
    calvin.serve()
