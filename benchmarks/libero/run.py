"""LIBERO stub: wrap OffScreenRenderEnv in the repo's env contract.

API from the LIBERO README: benchmark.get_benchmark_dict()[suite]().get_task(i),
OffScreenRenderEnv(bddl_file_name=...), env.set_init_state(...), env.step(7-D action).
LIBERO-Dynamic (arXiv 2610.24579) adds moving objects to these 40 tasks; its code was not
found, so question 2 uses plain LIBERO here until it is released.
"""
import os

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub

SUITE = os.environ.get("LIBERO_SUITE", "libero_spatial")


class LiberoEnv(BenchEnv):
    name = "libero"
    max_steps = 300       # TODO: upstream eval uses per-suite limits; copy them
    action_dim = 7        # xyz delta, rotation delta, gripper

    def __init__(self, task):
        super().__init__(task)
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        suite = benchmark.get_benchmark_dict()[SUITE]()
        t = suite.get_task(int(task))
        self.language = t.language
        self.init_states = suite.get_task_init_states(int(task))
        bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)

    def reset(self, seed):
        self._success = False
        self.env.seed(seed)
        self.env.reset()
        obs = self.env.set_init_state(self.init_states[seed % len(self.init_states)])
        return self._numeric(obs)

    def step(self, action):
        obs, reward, done, info = self.env.step(self.map_action(action).tolist())
        self._success = self._success or bool(done)   # LIBERO sets done on success
        return self._numeric(obs), bool(done), info

    def _numeric(self, obs):
        # TODO: object poses are in obs as "<object>_pos" keys; keep the ones the task names.
        return {k: v for k, v in obs.items() if not k.endswith("_image")}

    def describe(self):
        return (f"LIBERO {SUITE} task: {self.language}. Action: 7 numbers "
                "[dx, dy, dz, droll, dpitch, dyaw, gripper], each in [-1, 1].")


if __name__ == "__main__":
    main_stub(LiberoEnv, "0", "bash benchmarks/libero/get.sh")
