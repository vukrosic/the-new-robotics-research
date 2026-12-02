"""Shared base class for the small-scale 2D robot environments.

Every environment uses the same contract:
    obs = env.reset(seed)                # dict of floats
    obs, done, info = env.step((vx, vy)) # action is clipped to max speed
    env.success() -> bool
    env.score() -> float in [0, 1]
    env.describe() -> str                # plain-text task for an LLM
    env.obs_to_text(obs) -> str
    env.max_steps                        # episode length limit
"""
import math

import numpy as np


class Env:
    name = "base"
    max_steps = 200
    max_speed = 0.02  # world units per step (speed limit on the (vx, vy) vector)
    kwargs = {}       # non-default constructor options; set by subclasses

    def tag(self) -> str:
        """Setting label used in replay file names, e.g. 'n_blocks=4'. Empty for defaults."""
        return "__".join(f"{k}={v}" for k, v in sorted(self.kwargs.items()))

    def spawn(self):
        """A fresh env with the same options."""
        return type(self)(**self.kwargs)

    def reset(self, seed: int) -> dict:
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def success(self) -> bool:
        raise NotImplementedError

    def score(self) -> float:
        return 1.0 if self.success() else 0.0

    def describe(self) -> str:
        raise NotImplementedError

    def obs_to_text(self, obs: dict) -> str:
        parts = []
        for k, v in obs.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        return ", ".join(parts)

    def clip_action(self, action) -> np.ndarray:
        """Turn any action into a finite 2-vector with norm <= max_speed."""
        try:
            a = np.asarray(action, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            a = np.zeros(2)
        if a.size < 2:
            a = np.zeros(2)
        a = a[:2].copy()
        if not np.all(np.isfinite(a)):
            a = np.zeros(2)
        n = math.hypot(a[0], a[1])
        if n > self.max_speed:
            a *= self.max_speed / n
        return a
