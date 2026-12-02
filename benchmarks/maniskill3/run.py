"""ManiSkill3 stub. State observations make obs_to_text easy, so this is the cheapest
big-benchmark home for questions 1, 3 and 4. Task list: maniskill.readthedocs.io.

TODO: confirm obs_mode / control_mode names against the installed version's docs.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub


class ManiSkillEnv(BenchEnv):
    name = "maniskill3"
    max_steps = 100
    action_dim = 4          # pd_ee_delta_pos: dx, dy, dz, gripper (TODO: confirm)

    def __init__(self, task):
        super().__init__(task)
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401  registers the tasks
        self.env = gym.make(task, obs_mode="state_dict", control_mode="pd_ee_delta_pos",
                            num_envs=1, max_episode_steps=self.max_steps)

    def reset(self, seed):
        self._success = False
        obs, _ = self.env.reset(seed=seed)
        return self._flat(obs)

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(self.map_action(action))
        self._success = self._success or bool(np.asarray(info.get("success", False)).any())
        return self._flat(obs), bool(np.asarray(term).any() or np.asarray(trunc).any()), info

    def _flat(self, obs, prefix=""):
        # state_dict obs is nested (agent / extra). TODO: keep only task-relevant keys.
        out = {}
        for k, v in obs.items():
            if isinstance(v, dict):
                out.update(self._flat(v, f"{prefix}{k}."))
            else:
                out[prefix + k] = np.asarray(v).reshape(-1)
        return out

    def describe(self):
        return (f"ManiSkill3 task {self.task}. Action: [dx, dy, dz, gripper] in [-1, 1]. "
                "TODO: add the task goal in words.")


if __name__ == "__main__":
    main_stub(ManiSkillEnv, "PickCube-v1", "bash benchmarks/maniskill3/get.sh")
