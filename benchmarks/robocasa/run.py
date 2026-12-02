"""RoboCasa stub. Long kitchen tasks with many objects: a home for questions 3, 10 and 11.

API from the RoboCasa README: gym.make("robocasa/PickPlaceCounterToCabinet", split="pretrain",
seed=0). TODO: confirm the success key in info and the action layout for the default robot
(mobile base + arm + gripper, so more than 7 numbers).
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub


class RoboCasaEnv(BenchEnv):
    name = "robocasa"
    max_steps = 500         # TODO: per-task horizons (v1.0.1 raised them 1.5x)
    action_dim = 12         # TODO: confirm for the default robot

    def __init__(self, task):
        super().__init__(task)
        import gymnasium as gym
        import robocasa  # noqa: F401
        self.env = gym.make(f"robocasa/{task}", split="pretrain", seed=None)

    def reset(self, seed):
        self._success = False
        obs, _ = self.env.reset(seed=seed)
        return {k: v for k, v in obs.items() if "image" not in k}

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(self.map_action(action))
        self._success = self._success or bool(info.get("success", False))  # TODO: confirm key
        return {k: v for k, v in obs.items() if "image" not in k}, bool(term or trunc), info

    def describe(self):
        return f"RoboCasa kitchen task {self.task}. TODO: language goal and action layout."


if __name__ == "__main__":
    main_stub(RoboCasaEnv, "PickPlaceCounterToCabinet", "bash benchmarks/robocasa/get.sh")
