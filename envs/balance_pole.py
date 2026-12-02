"""BalancePole: keep a pole upright on a cart that moves along a 1D track (cart-pole style).

Standard cart-pole equations (gravity 9.8, cart mass 1.0, pole mass 0.1, pole half-length 0.5,
time step 0.02 s), integrated with explicit Euler. The action is 2D to match the other envs:
vx sets the push force on the cart (force = 10 N * vx / max_speed, after clipping); vy is ignored.
Small random force kicks every step (from the seed) mean the pole must be balanced actively.

delay_steps > 0 is the thinking-delay knob: the observed cart and pole state is that many
steps (of 0.02 s) old. Success: the pole stays within 0.4 rad of upright and the cart stays
within |x| <= 2.4 for all max_steps steps.
"""
import math

import numpy as np

from .base import Env


class BalancePoleEnv(Env):
    name = "balance_pole"
    max_steps = 200
    max_speed = 0.02  # vx in [-0.02, 0.02] maps to force in [-10, 10] N
    gravity = 9.8
    cart_mass = 1.0
    pole_mass = 0.1
    half_length = 0.5
    force_max = 10.0
    dt = 0.02
    angle_limit = 0.4
    x_limit = 2.4
    kick_std = 1.0  # N, random force added each step

    def __init__(self, delay_steps: int = 0):
        self.delay_steps = int(delay_steps)

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        self.state = rng.uniform(-0.05, 0.05, size=4)  # x, x_dot, theta, theta_dot
        self.kicks = rng.normal(0.0, self.kick_std, size=self.max_steps + 1)
        self.history = [self.state.copy()]
        self.t = 0
        self.failed = False
        return self._obs()

    def _obs(self) -> dict:
        seen = self.history[max(0, self.t - self.delay_steps)]
        return {
            "step": self.t,
            "cart_x": float(seen[0]), "cart_v": float(seen[1]),
            "pole_angle": float(seen[2]), "pole_angular_v": float(seen[3]),
            "obs_delay_steps": self.delay_steps,
        }

    def step(self, action):
        a = self.clip_action(action)
        force = self.force_max * float(np.clip(a[0] / self.max_speed, -1.0, 1.0)) + self.kicks[self.t]
        x, xd, th, thd = self.state
        m, M, l, g = self.pole_mass, self.cart_mass, self.half_length, self.gravity
        total = m + M
        c, s = math.cos(th), math.sin(th)
        tmp = (force + m * l * thd * thd * s) / total
        thacc = (g * s - c * tmp) / (l * (4.0 / 3.0 - m * c * c / total))
        xacc = tmp - m * l * thacc * c / total
        x += self.dt * xd
        xd += self.dt * xacc
        th += self.dt * thd
        thd += self.dt * thacc
        self.state = np.array([x, xd, th, thd])
        self.history.append(self.state.copy())
        self.t += 1
        if abs(th) > self.angle_limit or abs(x) > self.x_limit:
            self.failed = True
        done = self.failed or self.t >= self.max_steps
        return self._obs(), done, {"pole_angle": float(th), "cart_x": float(x)}

    def success(self) -> bool:
        return (not self.failed) and self.t >= self.max_steps

    def score(self) -> float:
        return self.t / self.max_steps if self.failed else (1.0 if self.success() else 0.0)

    def describe(self) -> str:
        delay = (
            f"The state you observe is {self.delay_steps} steps ({self.delay_steps * self.dt:.2f} s) old "
            "(the world kept moving while you were thinking).\n"
            if self.delay_steps else ""
        )
        return (
            "Task: BALANCE POLE (cart-pole). A cart moves left and right on a 1D track; a pole is "
            "hinged on top of it and falls unless the cart moves under it.\n"
            f"- Physics: gravity {self.gravity}, cart mass {self.cart_mass}, pole mass {self.pole_mass}, "
            f"pole half-length {self.half_length}, time step {self.dt} s. Random force kicks "
            f"(std {self.kick_std} N) push the cart every step.\n"
            "- pole_angle is in radians, 0 is upright, positive means the pole leans toward +x. "
            "Pushing the cart toward +x makes the pole lean toward -x.\n"
            "Observation fields: step (int), cart_x, cart_v, pole_angle, pole_angular_v, obs_delay_steps (int).\n"
            + delay +
            f"Action: (vx, vy). Only vx is used: force on the cart = {self.force_max} N * vx / {self.max_speed}, "
            f"so vx in [-{self.max_speed}, {self.max_speed}] gives full left to full right push. vy is ignored.\n"
            f"Success: |pole_angle| <= {self.angle_limit} and |cart_x| <= {self.x_limit} for all "
            f"{self.max_steps} steps. The episode ends early if either limit is broken."
        )


def scripted_policy(obs, vmax=0.02):
    """PD control on pole angle plus a weak pull of the cart back to the centre.

    Uses the observation as if it were current (no delay compensation).
    """
    u = (30.0 * obs["pole_angle"] + 6.0 * obs["pole_angular_v"]
         + 0.6 * obs["cart_x"] + 1.2 * obs["cart_v"])
    f = float(np.clip(u / BalancePoleEnv.force_max, -1.0, 1.0))
    return (f * vmax, 0.0)
