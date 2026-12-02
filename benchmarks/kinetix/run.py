"""Kinetix stub. 2D, CPU, tiny policies: the home for questions 8 (LLM writes weights) and
14 (shrink a policy), and a fast test bed for 16 (the world keeps moving while the LLM thinks).

Every Kinetix task has one goal: make green touch blue without green touching red.
API from the Kinetix README (gymnax style): make_kinetix_env(...), env.reset(rng, params),
env.step(rng, state, action, params). TODO: imports and level loading by file name
(upstream: train_levels_list='["s/h4_thrust_aim.json"]'); symbolic obs instead of pixels.
"""
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv, main_stub


class KinetixEnv(BenchEnv):
    name = "kinetix"
    max_steps = 256         # TODO: confirm the default episode length

    def __init__(self, task):
        super().__init__(task)
        # TODO: from kinetix... import make_kinetix_env, EnvParams, StaticEnvParams,
        #       ObservationType, ActionType, and a level loader for `task`.
        raise NotImplementedError("fill the imports from the installed kinetix-env version")

    def reset(self, seed):
        import jax
        self._success = False
        self.rng = jax.random.PRNGKey(seed)
        self.obs, self.state = self.env.reset(self.rng, self.params)
        return {"obs": np.asarray(self.obs)}

    def step(self, action):
        import jax
        self.rng, k = jax.random.split(self.rng)
        self.obs, self.state, reward, done, info = self.env.step(k, self.state, action, self.params)
        self._success = self._success or float(reward) > 0   # TODO: confirm success signal
        return {"obs": np.asarray(self.obs)}, bool(done), info

    def describe(self):
        return ("Kinetix 2D physics level. Goal: make the green shape touch the blue shape "
                "without green touching red. TODO: describe motors and thrusters for this level.")


if __name__ == "__main__":
    main_stub(KinetixEnv, "s/h4_thrust_aim.json", "bash benchmarks/kinetix/get.sh")
