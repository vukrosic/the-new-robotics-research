"""MovingTarget: a disc robot must stay close to a target that moves on a smooth random path.

The target moves at 85% of the robot's max speed and turns smoothly (random turn rate),
bouncing off an inner box. Score = fraction of the last 150 steps where the robot centre is
within 0.06 of the true target position. Success = score >= 0.5.

delay_steps > 0 makes the observed target position (and its velocity estimate) that many
steps old. This is for the latency track: a controller that thinks slowly sees an old world.

Difficulty options (defaults give the original task):
- target_speed: target speed as a multiple of the robot's max speed (default 0.85; 0 = still).
- knock_at: at this step the target jumps to a random spot once and continues from there.
"""
import math

import numpy as np

from .base import Env


class MovingTargetEnv(Env):
    name = "moving_target"
    max_steps = 200
    max_speed = 0.02
    track_radius = 0.06
    score_window = 150
    success_threshold = 0.5

    def __init__(self, delay_steps: int = 0, target_speed: float = 0.85, knock_at: int = None):
        self.delay_steps = int(delay_steps)
        self.speed_mult = float(target_speed)
        self.target_speed = round(self.speed_mult * self.max_speed, 6)
        self.knock_at = None if knock_at is None else int(knock_at)
        self.kwargs = {}
        if self.delay_steps:
            self.kwargs["delay_steps"] = self.delay_steps
        if self.speed_mult != 0.85:
            self.kwargs["target_speed"] = self.speed_mult
        if self.knock_at is not None:
            self.kwargs["knock_at"] = self.knock_at

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        n = self.max_steps + 1
        path = np.zeros((n, 2))
        path[0] = rng.uniform(0.25, 0.75, size=2)
        heading = rng.uniform(0, 2 * math.pi)
        turn = 0.0
        lo, hi = 0.1, 0.9
        for t in range(1, n):
            turn = 0.9 * turn + rng.normal(0.0, 0.015)
            turn = float(np.clip(turn, -0.08, 0.08))
            heading += turn
            v = self.target_speed * np.array([math.cos(heading), math.sin(heading)])
            p = path[t - 1] + v
            if p[0] < lo or p[0] > hi:
                v[0] = -v[0]
            if p[1] < lo or p[1] > hi:
                v[1] = -v[1]
            heading = math.atan2(v[1], v[0])
            path[t] = np.clip(path[t - 1] + v, lo, hi)
            if self.knock_at is not None and t == self.knock_at:
                path[t] = np.random.default_rng([seed, 7]).uniform(lo, hi, size=2)
        self.path = path
        ang = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0.15, 0.25)
        self.robot = np.clip(path[0] + r * np.array([math.cos(ang), math.sin(ang)]), 0.0, 1.0)
        self.t = 0
        self.hits = 0
        return self._obs()

    def _target_at(self, t: int) -> np.ndarray:
        return self.path[max(0, min(t, len(self.path) - 1))]

    def _obs(self) -> dict:
        seen = max(0, self.t - self.delay_steps)
        p = self._target_at(seen)
        prev = self._target_at(seen - 1) if seen > 0 else p
        v = p - prev
        return {
            "step": self.t,
            "robot_x": float(self.robot[0]), "robot_y": float(self.robot[1]),
            "target_x": float(p[0]), "target_y": float(p[1]),
            "target_vx": float(v[0]), "target_vy": float(v[1]),
            "obs_delay_steps": self.delay_steps,
        }

    def step(self, action):
        a = self.clip_action(action)
        self.robot = np.clip(self.robot + a, 0.0, 1.0)
        self.t += 1
        target = self._target_at(self.t)
        dist = float(np.linalg.norm(target - self.robot))
        if self.t > self.max_steps - self.score_window and dist < self.track_radius:
            self.hits += 1
        done = self.t >= self.max_steps
        return self._obs(), done, {"dist_to_target": dist}

    def score(self) -> float:
        return self.hits / self.score_window

    def success(self) -> bool:
        return self.score() >= self.success_threshold

    def describe(self) -> str:
        delay = (
            f"The target position you observe is {self.delay_steps} steps old.\n"
            if self.delay_steps else ""
        )
        if self.speed_mult == 0:
            motion = "- A target stays still at one spot inside [0.1, 0.9] x [0.1, 0.9].\n"
        else:
            pct = f"{self.speed_mult * 100:.0f}%"
            motion = (
                f"- A target moves on a smooth, randomly turning path at speed {self.target_speed} per step "
                f"({pct} of the robot's max speed), staying inside [0.1, 0.9] x [0.1, 0.9] and bouncing off "
                "that box. Its future path is not known in advance.\n")
        if self.knock_at is not None:
            motion += ("- Disturbance: once during the episode, at a step you are not told in advance, "
                       "the target jumps to a random spot and continues from there.\n")
        return (
            "Task: MOVING TARGET. A 2D world spans x in [0, 1] and y in [0, 1] (+x right, +y up).\n"
            "- The robot is a point you control by velocity.\n"
            + motion +
            "Observation fields: step (int), robot_x, robot_y, target_x, target_y, "
            "target_vx, target_vy (the target's movement over its last step), obs_delay_steps (int).\n"
            + delay +
            f"Action: (vx, vy) = robot displacement per step. If sqrt(vx^2+vy^2) exceeds {self.max_speed}, "
            f"the action is scaled down to speed {self.max_speed}.\n"
            f"Score: fraction of the last {self.score_window} of {self.max_steps} steps in which the robot "
            f"is within {self.track_radius} of the target. Success: score >= {self.success_threshold}."
        )
