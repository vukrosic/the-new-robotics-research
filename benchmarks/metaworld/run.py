"""Meta-World stub. State vector observations, CPU only, 50 tasks: the easiest step up
from envs/ for questions 1, 7, 8, 12 and 14.

API from the Meta-World README: gym.make("Meta-World/MT1", env_name="reach-v3", seed=s).
Obs is a state vector (hand xyz, gripper, object poses, goal; 39 numbers in v2, TODO confirm for v3). TODO: name the slices so
obs_to_text prints "hand=..., object=..., goal=..." instead of 39 bare numbers.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub


class MetaWorldEnv(BenchEnv):
    name = "metaworld"
    max_steps = 500
    action_dim = 4          # dx, dy, dz, gripper in [-1, 1]

    def __init__(self, task):
        super().__init__(task)
        self.task = task

    def reset(self, seed):
        import gymnasium as gym
        import metaworld  # noqa: F401  registers Meta-World/* envs
        self._success = False
        self.env = gym.make("Meta-World/MT1", env_name=self.task, seed=seed)
        obs, _ = self.env.reset()
        return {"state": np.asarray(obs)}

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(self.map_action(action))
        self._success = self._success or bool(info.get("success", 0))
        return {"state": np.asarray(obs)}, bool(term or trunc or self._success), info

    def obs_to_text(self, obs):
        s = obs["state"]
        return f"hand={s[0:3].round(4).tolist()}, gripper={s[3]:.3f}, rest={s[4:].round(4).tolist()}"

    def describe(self):
        return (f"Meta-World task {self.task}. Action: [dx, dy, dz, gripper] in [-1, 1]. "
                "TODO: one sentence goal per task.")


if __name__ == "__main__":
    main_stub(MetaWorldEnv, "reach-v3", "bash benchmarks/metaworld/get.sh")
