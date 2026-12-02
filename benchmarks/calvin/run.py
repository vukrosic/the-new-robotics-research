"""CALVIN stub: an LLM as CALVIN's CustomModel.

CALVIN's evaluate_policy.py calls CustomModel.__init__(), reset() at the start of each
5-task chain, and step(obs, goal) every step, which returns the action. Long chains make it
the home for question 6 (when should the LLM step in) and long-horizon planning.

TODO: obs has "robot_obs" (proprio) and "scene_obs" (object states) plus images; confirm
names in the installed version. goal is the language instruction for the current subtask.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv


class LLMCustomModel:
    """Drop-in for CustomModel in evaluate_policy.py. Calls the LLM every `every` steps."""

    def __init__(self, backend, every=10):
        self.backend, self.every = backend, every
        self.view = BenchEnv("calvin")
        self.view.action_dim = 7    # TODO: rel vs abs actions depend on the dataset config

    def reset(self):
        self.t, self.action = 0, np.zeros(7)

    def step(self, obs, goal):
        from harnesses.llm_every_step import SYSTEM, parse_action
        if self.t % self.every == 0:
            numeric = {k: obs[k] for k in ("robot_obs", "scene_obs") if k in obs}
            prompt = (f"Instruction: {goal}\nObservation: {self.view.obs_to_text(numeric)}\n"
                      "TODO: action format text. Reply with JSON.")
            a = parse_action(self.backend.complete(prompt, SYSTEM).text)
            self.action = self.view.map_action(a or (0.0, 0.0))
        self.t += 1
        return self.action


if __name__ == "__main__":
    print("Stub. Install with benchmarks/calvin/get.sh, then import LLMCustomModel in "
          "evaluate_policy.py and run it with --custom_model.")
