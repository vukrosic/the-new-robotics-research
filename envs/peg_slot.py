"""PegSlot: move a disc peg through a narrow slot in a wall without touching the wall.

Precision test. A wall stands at x in [0.48, 0.52] with one slot (gap). The gap is
2 * peg_radius + clearance wide, so `clearance` is the precision knob (smaller = harder).

Two kinds of noise make precision matter, both drawn from the episode seed:
- sensor noise: the observed peg position has Gaussian noise (std obs_noise) each step;
- actuator noise: each executed move gets Gaussian noise with std act_noise * |action|
  per axis (a fast move is less precise than a slow one).
If the peg touches the wall, it jams and the episode ends as a failure.
Success: the peg centre gets within goal_radius of the goal point behind the wall.
"""
import math

import numpy as np

from .base import Env


class PegSlotEnv(Env):
    name = "peg_slot"
    max_steps = 200
    max_speed = 0.02
    peg_radius = 0.03
    wall_x0 = 0.48
    wall_x1 = 0.52
    goal_radius = 0.05

    def __init__(self, clearance: float = 0.02, obs_noise: float = 0.002, act_noise: float = 0.15):
        self.clearance = float(clearance)
        self.obs_noise = float(obs_noise)
        self.act_noise = float(act_noise)

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng([seed, 1])
        self.gap = 2 * self.peg_radius + self.clearance
        self.slot_y = float(rng.uniform(0.25, 0.75))
        self.peg = np.array([rng.uniform(0.08, 0.3), rng.uniform(0.08, 0.92)])
        self.goal = np.array([rng.uniform(0.7, 0.9), rng.uniform(0.2, 0.8)])
        self.t = 0
        self.jammed = False
        self.d0 = float(np.linalg.norm(self.goal - self.peg))
        return self._obs()

    def _obs(self) -> dict:
        seen = self.peg + self.rng.normal(0.0, self.obs_noise, size=2)
        return {
            "step": self.t,
            "peg_x": float(seen[0]), "peg_y": float(seen[1]),
            "slot_y": self.slot_y, "slot_width": float(self.gap),
            "goal_x": float(self.goal[0]), "goal_y": float(self.goal[1]),
            "jammed": int(self.jammed),
        }

    def _touches_wall(self, p) -> bool:
        r = self.peg_radius
        lo = self.slot_y - self.gap / 2
        hi = self.slot_y + self.gap / 2
        for y0, y1 in ((0.0, lo), (hi, 1.0)):
            cx = min(max(p[0], self.wall_x0), self.wall_x1)
            cy = min(max(p[1], y0), y1)
            if math.hypot(p[0] - cx, p[1] - cy) < r:
                return True
        return False

    def step(self, action):
        a = self.clip_action(action)
        if not self.jammed:
            a = a + self.rng.normal(0.0, 1.0, size=2) * self.act_noise * float(np.linalg.norm(a))
            r = self.peg_radius
            self.peg = np.clip(self.peg + a, r, 1 - r)
            if self._touches_wall(self.peg):
                self.jammed = True
        self.t += 1
        done = self.jammed or self.success() or self.t >= self.max_steps
        return self._obs(), done, {"peg_to_goal": float(np.linalg.norm(self.goal - self.peg)),
                                   "jammed": self.jammed}

    def success(self) -> bool:
        return (not self.jammed) and bool(np.linalg.norm(self.goal - self.peg) < self.goal_radius)

    def score(self) -> float:
        if self.success():
            return 1.0
        d = float(np.linalg.norm(self.goal - self.peg))
        return max(0.0, 1.0 - d / self.d0)

    def describe(self) -> str:
        return (
            "Task: PEG SLOT. A 2D world spans x in [0, 1] and y in [0, 1] (+x right, +y up).\n"
            f"- The robot holds a disc peg of radius {self.peg_radius}. You control its velocity.\n"
            f"- A wall fills x in [{self.wall_x0}, {self.wall_x1}] for all y, except one slot centred "
            f"at y = slot_y with width slot_width = 2 * {self.peg_radius} + clearance "
            f"(clearance = {self.clearance}). The peg starts left of the wall; the goal is right of it.\n"
            "- If the peg touches the wall it jams and the episode ends as a failure.\n"
            f"- The observed peg position has sensor noise (std {self.obs_noise}). Each move also has "
            f"actuator noise: per axis, std {self.act_noise} times the speed of that move, so slow "
            "moves are more precise.\n"
            "Observation fields: step (int), peg_x, peg_y (noisy), slot_y, slot_width, goal_x, goal_y, "
            "jammed (0 or 1).\n"
            f"Action: (vx, vy) = peg displacement per step. If sqrt(vx^2+vy^2) exceeds {self.max_speed}, "
            f"the action is scaled down to speed {self.max_speed}.\n"
            f"Success: the peg centre is within {self.goal_radius} of the goal without ever touching "
            f"the wall. The episode ends on success, on a jam, or after {self.max_steps} steps."
        )


def scripted_policy(obs, vmax=0.02, slow=0.004):
    """Line up in front of the slot, creep through slowly, then go to the goal.

    Uses obs only (no memory): it does not average out the sensor noise.
    """
    p = np.array([obs["peg_x"], obs["peg_y"]])
    sy = obs["slot_y"]
    goal = np.array([obs["goal_x"], obs["goal_y"]])
    x0, x1, r = PegSlotEnv.wall_x0, PegSlotEnv.wall_x1, PegSlotEnv.peg_radius
    if p[0] > x1 + r + 0.01:  # through the wall: head for the goal
        d = goal - p
        n = math.hypot(*d)
        return tuple(d / n * min(vmax, n)) if n > 1e-9 else (0.0, 0.0)
    entry_x = x0 - r - 0.03
    if p[0] < entry_x - 0.005 or abs(p[1] - sy) > 0.004:
        if p[0] > entry_x:  # close to the wall but off-line: correct y only, slowly
            return (0.0, float(np.clip(sy - p[1], -slow, slow)))
        d = np.array([entry_x, sy]) - p
        n = math.hypot(*d)
        return tuple(d / n * min(vmax, n)) if n > 1e-9 else (0.0, 0.0)
    # aligned in front of or inside the slot: creep in +x, correcting y
    return (slow, float(np.clip(0.5 * (sy - p[1]), -slow, slow)))
