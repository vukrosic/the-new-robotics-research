"""CatchBall: move a disc robot under a falling ball and catch it before it hits the floor.

A ball is thrown from the upper part of the world with a random velocity, falls under gravity
and bounces off the side walls. Small random wind kicks change its velocity every step, so the
landing point cannot be computed exactly from the first frame.

delay_steps > 0 is the thinking-delay knob: the observed ball (position and velocity) is that
many steps old, as if the world kept moving while the controller was thinking.
Success: the robot centre comes within catch_radius of the ball before the ball reaches y = 0.
"""
import math

import numpy as np

from .base import Env


class CatchBallEnv(Env):
    name = "catch_ball"
    max_steps = 200
    max_speed = 0.02
    gravity = 0.0004   # world units per step^2, pointing -y
    wind = 0.0012      # std of the random velocity kick per step, per axis
    catch_radius = 0.03
    robot_y_max = 0.4  # the robot stays in the lower band y in [0, robot_y_max]

    def __init__(self, delay_steps: int = 0):
        self.delay_steps = int(delay_steps)

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        n = self.max_steps + 1
        pos = np.zeros((n, 2))
        vel = np.zeros((n, 2))
        pos[0] = [rng.uniform(0.1, 0.9), rng.uniform(0.75, 0.95)]
        vel[0] = [rng.uniform(-0.012, 0.012), rng.uniform(0.0, 0.006)]
        kicks = rng.normal(0.0, self.wind, size=(n, 2))
        for t in range(1, n):
            v = vel[t - 1] + np.array([0.0, -self.gravity]) + kicks[t]
            p = pos[t - 1] + v
            if p[0] < 0.0:
                p[0], v[0] = -p[0], -v[0]
            if p[0] > 1.0:
                p[0], v[0] = 2.0 - p[0], -v[0]
            pos[t], vel[t] = p, v
        self.pos, self.vel = pos, vel
        self.robot = np.array([rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.2)])
        self.t = 0
        self.caught = False
        self.landed = False
        self.miss = None
        return self._obs()

    def _obs(self) -> dict:
        seen = max(0, self.t - self.delay_steps)
        p, v = self.pos[seen], self.vel[seen]
        return {
            "step": self.t,
            "robot_x": float(self.robot[0]), "robot_y": float(self.robot[1]),
            "ball_x": float(p[0]), "ball_y": float(p[1]),
            "ball_vx": float(v[0]), "ball_vy": float(v[1]),
            "obs_delay_steps": self.delay_steps,
        }

    def step(self, action):
        a = self.clip_action(action)
        self.robot = np.array([min(max(self.robot[0] + a[0], 0.0), 1.0),
                               min(max(self.robot[1] + a[1], 0.0), self.robot_y_max)])
        self.t += 1
        ball = self.pos[min(self.t, len(self.pos) - 1)]
        dist = float(np.linalg.norm(ball - self.robot))
        if not self.landed and dist < self.catch_radius:
            self.caught = True
        if not self.caught and ball[1] <= 0.0:
            self.landed = True
            self.miss = abs(float(ball[0] - self.robot[0]))
        done = self.caught or self.landed or self.t >= self.max_steps
        return self._obs(), done, {"dist_to_ball": dist}

    def success(self) -> bool:
        return self.caught

    def score(self) -> float:
        if self.caught:
            return 1.0
        if self.miss is None:
            return 0.0
        return max(0.0, 1.0 - self.miss / 0.5)

    def describe(self) -> str:
        delay = (
            f"The ball position and velocity you observe are {self.delay_steps} steps old "
            "(the world kept moving while you were thinking).\n"
            if self.delay_steps else ""
        )
        return (
            "Task: CATCH BALL. A 2D world spans x in [0, 1] and y in [0, 1] (+x right, +y up).\n"
            f"- The robot is a point you control by velocity. It stays in the band y in [0, {self.robot_y_max}].\n"
            f"- A ball starts high with a random velocity and falls under gravity {self.gravity} per step^2 "
            "(added to its y velocity each step, pointing down). It bounces off the walls x = 0 and x = 1. "
            f"Random wind changes its velocity a little every step (std {self.wind} per axis).\n"
            "Observation fields: step (int), robot_x, robot_y, ball_x, ball_y, ball_vx, ball_vy "
            "(ball velocity per step), obs_delay_steps (int).\n"
            + delay +
            f"Action: (vx, vy) = robot displacement per step. If sqrt(vx^2+vy^2) exceeds {self.max_speed}, "
            f"the action is scaled down to speed {self.max_speed}.\n"
            f"Success: the robot comes within {self.catch_radius} of the ball before the ball reaches y = 0. "
            f"The episode ends on a catch, when the ball lands, or after {self.max_steps} steps."
        )


def scripted_policy(obs, vmax=0.02):
    """Predict where the ball crosses the robot's height and go there.

    Treats the observation as current: it does not extrapolate over obs_delay_steps,
    so it plays the part of a controller that does not know how slow it is.
    """
    g = CatchBallEnv.gravity
    rx, ry = obs["robot_x"], obs["robot_y"]
    bx, by, vx, vy = obs["ball_x"], obs["ball_y"], obs["ball_vx"], obs["ball_vy"]
    # time until the ball falls to height ry: by + vy t - g t^2 / 2 = ry
    disc = vy * vy + 2 * g * (by - ry)
    t = (vy + math.sqrt(disc)) / g if disc > 0 else 0.0
    x = bx + vx * t
    x = x % 2.0
    x = 2.0 - x if x > 1.0 else x  # fold wall bounces
    dx = x - rx
    dy = min(0.1, by) - ry if by < 0.15 else 0.0  # meet the ball near the end
    d = math.hypot(dx, dy)
    return (dx / d * min(vmax, d), dy / d * min(vmax, d)) if d > 1e-9 else (0.0, 0.0)
