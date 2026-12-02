"""Hand-written baseline policies (no LLM). Also the expert for behaviour cloning."""
import math

import numpy as np

from envs import balance_pole, catch_ball, hidden_goal, peg_slot, shell_game

from .base import Harness, make_row, run_episode

VMAX = 0.02


def _unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-9 else np.zeros(2)


def push_policy(obs, vmax=VMAX, r_robot=0.025, r_block=0.05):
    """Get behind the block (opposite the goal), then push toward the goal."""
    robot = np.array([obs["robot_x"], obs["robot_y"]])
    block = np.array([obs["block_x"], obs["block_y"]])
    goal = np.array([obs["goal_x"], obs["goal_y"]])
    R = r_robot + r_block
    d = _unit(goal - block)
    behind = block - d * (R + 0.01)
    rel = robot - block
    along = float(rel @ d)                     # < 0 means robot is behind the block
    perp = np.array([-d[1], d[0]])
    side = float(rel @ perp)
    lateral = abs(side)
    if along < -0.5 * R and lateral < 0.25 * R:
        # aligned behind the block: push, steering back onto the block-goal line
        v = d * vmax - perp * side * 0.5
        return tuple(_unit(v) * vmax)
    if along > -0.5 * R:
        # in front of or beside the block: walk around it on the near side
        s = 1.0 if side >= 0 else -1.0
        wp = block + perp * s * (R + 0.03) - d * R
        return tuple(_unit(wp - robot) * vmax)
    return tuple(_unit(behind - robot) * min(vmax, math.hypot(*(behind - robot))))


def push_any_policy(obs, vmax=VMAX, goal_radius=0.05):
    """Push with any number of blocks: work on the lowest-numbered block not yet in its goal.

    When every block is in, stand still (matters when knock_at keeps the episode running).
    """
    if "block_x" in obs:
        pairs = [("block_x", "block_y", "goal_x", "goal_y")]
    else:
        n = sum(1 for k in obs if k.startswith("block") and k.endswith("_x"))
        pairs = [(f"block{i}_x", f"block{i}_y", f"goal{i}_x", f"goal{i}_y") for i in range(1, n + 1)]
    for bx, by, gx, gy in pairs:
        if math.hypot(obs[gx] - obs[bx], obs[gy] - obs[by]) >= goal_radius * 0.8:
            sub = {"robot_x": obs["robot_x"], "robot_y": obs["robot_y"], "block_x": obs[bx],
                   "block_y": obs[by], "goal_x": obs[gx], "goal_y": obs[gy]}
            return push_policy(sub, vmax)
    return (0.0, 0.0)


def moving_target_policy(obs, vmax=VMAX):
    """Feedforward target velocity + proportional correction; extrapolate over any delay."""
    robot = np.array([obs["robot_x"], obs["robot_y"]])
    tv = np.array([obs["target_vx"], obs["target_vy"]])
    delay = obs.get("obs_delay_steps", 0)
    target = np.array([obs["target_x"], obs["target_y"]]) + tv * (delay + 1)
    v = tv + 0.3 * (target - robot)
    n = math.hypot(*v)
    return tuple(v * (vmax / n)) if n > vmax else tuple(v)


POLICIES = {"push": push_any_policy, "moving_target": moving_target_policy,
            "peg_slot": peg_slot.scripted_policy, "catch_ball": catch_ball.scripted_policy,
            "balance_pole": balance_pole.scripted_policy,
            "hidden_goal": hidden_goal.scripted_policy, "shell_game": shell_game.scripted_policy}


class Scripted(Harness):
    name = "scripted"

    def run(self, env, seeds, backend=None):
        policy = POLICIES[env.name]
        return [
            make_row(model="none", harness=self.name, env=env.name, seed=s,
                     outcome=run_episode(env, s, policy))
            for s in seeds
        ]
