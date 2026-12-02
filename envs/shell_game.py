"""ShellGame: a cue shows which cup hides the ball, then it is hidden; go to that cup later.

Memory test. n_cups cups stand in a row at y = 0.7. Phases:
- cue (cue_steps steps): obs shows cue_cup = the index of the correct cup;
- wait (delay_steps steps): cue_cup = -1 and the robot is held in place (actions ignored);
- go (go_steps steps): cue_cup = -1, the robot moves; the first cup it touches is its answer.
The observation holds only the current step, so the controller must remember the cue itself.
`delay_steps` is the knob (longer = harder for short memories); `n_cups` sets the guessing rate.
Success: the first cup touched is the correct one.
"""
import math

import numpy as np

from .base import Env


class ShellGameEnv(Env):
    name = "shell_game"
    max_speed = 0.02
    cue_steps = 5
    go_steps = 60
    cup_y = 0.7
    touch_radius = 0.05

    def __init__(self, delay_steps: int = 5, n_cups: int = 3):
        self.delay_steps = int(delay_steps)
        self.n_cups = int(n_cups)
        self.max_steps = self.cue_steps + self.delay_steps + self.go_steps
        self.cups_x = np.linspace(0.2, 0.8, self.n_cups) if self.n_cups > 1 else np.array([0.5])

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        self.answer = int(rng.integers(self.n_cups))
        self.robot = np.array([rng.uniform(0.3, 0.7), 0.2])
        self.t = 0
        self.touched = None
        return self._obs()

    def _phase(self) -> int:
        if self.t < self.cue_steps:
            return 0
        if self.t < self.cue_steps + self.delay_steps:
            return 1
        return 2

    def _obs(self) -> dict:
        ph = self._phase()
        obs = {
            "step": self.t,
            "phase": ph,
            "cue_cup": self.answer if ph == 0 else -1,
            "robot_x": float(self.robot[0]), "robot_y": float(self.robot[1]),
            "n_cups": self.n_cups,
        }
        for i, x in enumerate(self.cups_x):
            obs[f"cup{i}_x"] = float(x)
            obs[f"cup{i}_y"] = self.cup_y
        return obs

    def step(self, action):
        a = self.clip_action(action)
        if self._phase() == 2 and self.touched is None:
            self.robot = np.clip(self.robot + a, 0.0, 1.0)
            for i, x in enumerate(self.cups_x):
                if math.hypot(self.robot[0] - x, self.robot[1] - self.cup_y) < self.touch_radius:
                    self.touched = i
                    break
        self.t += 1
        done = self.touched is not None or self.t >= self.max_steps
        return self._obs(), done, {"touched": self.touched}

    def success(self) -> bool:
        return self.touched is not None and self.touched == self.answer

    def describe(self) -> str:
        return (
            "Task: SHELL GAME. A 2D world spans x in [0, 1] and y in [0, 1] (+x right, +y up).\n"
            f"- {self.n_cups} cups stand at y = {self.cup_y}; their positions are in the observation "
            "(cup0_x, cup0_y, cup1_x, ...). One cup hides a ball.\n"
            f"- Phase 0 (steps 0 to {self.cue_steps - 1}): cue_cup = the index of the cup with the ball.\n"
            f"- Phase 1 (next {self.delay_steps} steps): cue_cup = -1 and the robot cannot move.\n"
            f"- Phase 2 (last {self.go_steps} steps): cue_cup = -1 and you move the robot. The first cup "
            f"the robot comes within {self.touch_radius} of is your answer.\n"
            "Each observation shows only the current step: you must remember the cue yourself.\n"
            "Observation fields: step (int), phase (0, 1 or 2), cue_cup (int, -1 when hidden), robot_x, "
            "robot_y, n_cups, cupN_x, cupN_y for each cup.\n"
            f"Action: (vx, vy) = robot displacement per step (ignored outside phase 2). If sqrt(vx^2+vy^2) "
            f"exceeds {self.max_speed}, the action is scaled down to speed {self.max_speed}.\n"
            f"Success: the first cup touched is the cup with the ball. The episode ends on the first touch "
            f"or after {self.max_steps} steps."
        )


class WindowMemoryPolicy:
    """Remembers only its last `window` observations (like a controller with a short history).

    At the first phase-2 step it picks a cup: the cue if the cue is still inside the window,
    otherwise cup 0 (a guess). It then keeps that pick. Resets itself when it sees step == 0.
    """

    def __init__(self, window=10, vmax=0.02):
        self.window = window
        self.vmax = vmax
        self.hist = []
        self.choice = None

    def __call__(self, obs):
        if obs["step"] == 0:
            self.hist = []
            self.choice = None
        self.hist = (self.hist + [obs])[-self.window:]
        if obs["phase"] != 2:
            return (0.0, 0.0)
        if self.choice is None:
            cues = [o["cue_cup"] for o in self.hist if o["cue_cup"] >= 0]
            self.choice = cues[-1] if cues else 0
        k = self.choice
        d = np.array([obs[f"cup{k}_x"] - obs["robot_x"], obs[f"cup{k}_y"] - obs["robot_y"]])
        n = math.hypot(*d)
        return tuple(d / n * min(self.vmax, n)) if n > 1e-9 else (0.0, 0.0)


def make_policy(window=10):
    return WindowMemoryPolicy(window=window)


_default = WindowMemoryPolicy()


def scripted_policy(obs):
    """Window-memory policy with a 10-step history; resets whenever obs['step'] == 0."""
    return _default(obs)
