"""HiddenGoal: find a goal that is visible only when the robot is within view_radius of it.

Search test. The goal is a random point in [0.05, 0.95]^2. Outside view_radius the observation
says goal_visible = 0 and goal_x = goal_y = -1. The robot must search the world (and remember
where it has been) until the goal comes into view, then go to it.
`view_radius` is the knob: smaller = longer search. Success: robot within goal_radius of the goal.
"""
import math

import numpy as np

from .base import Env


class HiddenGoalEnv(Env):
    name = "hidden_goal"
    max_steps = 300
    max_speed = 0.02
    goal_radius = 0.03

    def __init__(self, view_radius: float = 0.15):
        self.view_radius = float(view_radius)

    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        self.goal = rng.uniform(0.05, 0.95, size=2)
        while True:
            self.robot = rng.uniform(0.05, 0.95, size=2)
            if np.linalg.norm(self.robot - self.goal) > max(0.3, self.view_radius + 0.05):
                break
        self.t = 0
        return self._obs()

    def _obs(self) -> dict:
        vis = bool(np.linalg.norm(self.goal - self.robot) <= self.view_radius)
        return {
            "step": self.t,
            "robot_x": float(self.robot[0]), "robot_y": float(self.robot[1]),
            "goal_visible": int(vis),
            "goal_x": float(self.goal[0]) if vis else -1.0,
            "goal_y": float(self.goal[1]) if vis else -1.0,
            "view_radius": self.view_radius,
        }

    def step(self, action):
        a = self.clip_action(action)
        self.robot = np.clip(self.robot + a, 0.0, 1.0)
        self.t += 1
        done = self.success() or self.t >= self.max_steps
        return self._obs(), done, {"dist_to_goal": float(np.linalg.norm(self.goal - self.robot))}

    def success(self) -> bool:
        return bool(np.linalg.norm(self.goal - self.robot) < self.goal_radius)

    def describe(self) -> str:
        return (
            "Task: HIDDEN GOAL. A 2D world spans x in [0, 1] and y in [0, 1] (+x right, +y up).\n"
            "- The robot is a point you control by velocity.\n"
            "- A goal point lies somewhere in [0.05, 0.95] x [0.05, 0.95]. You can see it only when the "
            f"robot is within view_radius = {self.view_radius} of it. Otherwise goal_visible = 0 and "
            "goal_x = goal_y = -1. The goal does not move. You must search and remember where you have looked.\n"
            "Observation fields: step (int), robot_x, robot_y, goal_visible (0 or 1), goal_x, goal_y, view_radius.\n"
            f"Action: (vx, vy) = robot displacement per step. If sqrt(vx^2+vy^2) exceeds {self.max_speed}, "
            f"the action is scaled down to speed {self.max_speed}.\n"
            f"Success: the robot is within {self.goal_radius} of the goal. The episode ends on success "
            f"or after {self.max_steps} steps."
        )


class SweepPolicy:
    """Lawnmower search with lanes 1.6 * view_radius apart; go straight to the goal once seen.

    Keeps state (the lane plan and the current waypoint). Call reset() or make a new one per
    episode; it also resets itself when it sees step == 0.
    """

    def __init__(self, vmax=0.02):
        self.vmax = vmax
        self.reset()

    def reset(self):
        self.waypoints = None
        self.i = 0

    def _plan(self, obs):
        r = obs["view_radius"]
        sp = max(0.02, 1.6 * r)
        lo, hi = min(r * 0.8, 0.5), max(1 - r * 0.8, 0.5)
        n = max(1, int(math.ceil((hi - lo) / sp)) + 1)
        xs = np.linspace(lo, hi, n)
        if obs["robot_x"] > 0.5:
            xs = xs[::-1]
        start_low = obs["robot_y"] < 0.5
        wps = []
        for k, x in enumerate(xs):
            ys = (lo, hi) if (k % 2 == 0) == start_low else (hi, lo)
            wps += [(x, ys[0]), (x, ys[1])]
        self.waypoints = wps
        self.i = 0

    def __call__(self, obs):
        if obs["step"] == 0 or self.waypoints is None:
            self._plan(obs)
        p = np.array([obs["robot_x"], obs["robot_y"]])
        if obs["goal_visible"]:
            target = np.array([obs["goal_x"], obs["goal_y"]])
        else:
            while self.i < len(self.waypoints) and np.linalg.norm(np.array(self.waypoints[self.i]) - p) < 0.01:
                self.i += 1
            if self.i >= len(self.waypoints):
                self.i = 0
            target = np.array(self.waypoints[self.i])
        d = target - p
        n = math.hypot(*d)
        return tuple(d / n * min(self.vmax, n)) if n > 1e-9 else (0.0, 0.0)


def make_policy():
    return SweepPolicy()


_default = SweepPolicy()


def scripted_policy(obs):
    """Module-level sweep policy; resets its plan whenever obs['step'] == 0."""
    return _default(obs)
