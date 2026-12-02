"""SimplerEnv stub. VLAs (RT-1, Octo, OpenVLA) already report scores here, so it is the
cheapest place to put an LLM next to a VLA (questions 10 and 11).

API from the SimplerEnv README: simpler_env.make(task), env.reset(),
env.get_language_instruction(), env.step(7-D action) -> obs, reward, done, truncated, info.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub


class SimplerEnvEnv(BenchEnv):
    name = "simplerenv"
    max_steps = 80          # TODO: copy per-task limits from upstream eval scripts
    action_dim = 7          # delta xyz, delta axis-angle rotation, gripper

    def __init__(self, task):
        super().__init__(task)
        import simpler_env
        self.env = simpler_env.make(task)

    def reset(self, seed):
        self._success = False
        obs, _ = self.env.reset(seed=seed)   # TODO: check reset kwargs for seeding
        self.instruction = self.env.get_language_instruction()
        return self._numeric(obs)

    def step(self, action):
        obs, _, done, trunc, info = self.env.step(self.map_action(action))
        self._success = self._success or bool(info.get("success", False))  # TODO: confirm key
        return self._numeric(obs), bool(done or trunc), info

    def _numeric(self, obs):
        # Obs is image-first. TODO: keep agent proprio; an image harness is needed for objects.
        agent = obs.get("agent", {})
        return {k: np.asarray(v).reshape(-1) for k, v in agent.items()}

    def describe(self):
        return (f"SimplerEnv task: {getattr(self, 'instruction', self.task)}. Action: 7 numbers "
                "[dx, dy, dz, rx, ry, rz, gripper].")


if __name__ == "__main__":
    main_stub(SimplerEnvEnv, "google_robot_pick_coke_can", "bash benchmarks/simplerenv/get.sh")
