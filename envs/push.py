"""Push: a disc robot pushes disc blocks into goal circles on a 2D table.

Physics is simple and kinematic:
- the robot moves by its clipped velocity each step;
- if robot and block overlap, the block is moved along the contact normal until
  they just touch (the robot never passes through a block);
- a block keeps 30% of each push as a slide that halves every step (small friction);
- blocks that overlap each other are pushed apart;
- robot and blocks stay inside the [0, 1] x [0, 1] table.

Difficulty options (defaults give the original single-block task):
- n_blocks: 1, 2 or 4 blocks, each with its own goal; success when every block is in its goal.
- knock_at: at this step one block jumps to a random spot once. With knock_at set the episode
  always runs max_steps steps and success is judged at the last step.
"""
import math

import numpy as np

from .base import Env


class PushEnv(Env):
    name = "push"
    max_steps = 200
    max_speed = 0.02
    robot_radius = 0.025
    block_radius = 0.05
    goal_radius = 0.05  # success when block centre is within this distance of goal centre
    slide_keep = 0.3
    slide_decay = 0.5

    def __init__(self, n_blocks: int = 1, knock_at: int = None):
        self.n_blocks = int(n_blocks)
        self.knock_at = None if knock_at is None else int(knock_at)
        if self.n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        self.kwargs = {}
        if self.n_blocks != 1:
            self.kwargs["n_blocks"] = self.n_blocks
        if self.knock_at is not None:
            self.kwargs["knock_at"] = self.knock_at

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int) -> dict:
        rng = np.random.default_rng(seed)
        R = self.robot_radius + self.block_radius
        if self.n_blocks == 1:  # original generator, kept bit-for-bit so old replays match
            block = rng.uniform(0.25, 0.75, size=2)
            while True:
                goal = rng.uniform(0.15, 0.85, size=2)
                if np.linalg.norm(goal - block) >= 0.25:
                    break
            while True:
                robot = rng.uniform(0.05, 0.95, size=2)
                if np.linalg.norm(robot - block) >= R + 0.05:
                    break
            self.blocks, self.goals, self.robot = block[None].copy(), goal[None].copy(), robot
        else:
            self._reset_multi(rng)
        self.block_vel = np.zeros_like(self.blocks)
        self.t = 0
        self.d0 = np.linalg.norm(self.goals - self.blocks, axis=1)
        self.knock_rng = np.random.default_rng([seed, 7])
        return self._obs()

    def _reset_multi(self, rng):
        n, rb, gr = self.n_blocks, self.block_radius, self.goal_radius
        R = self.robot_radius + rb
        for _ in range(1000):
            blocks, goals = [], []
            ok = True
            for i in range(n):
                for _ in range(200):
                    b = rng.uniform(0.2, 0.8, size=2)
                    if all(np.linalg.norm(b - o) >= 2 * rb + 0.06 for o in blocks):
                        blocks.append(b)
                        break
                else:
                    ok = False
                    break
            if not ok:
                continue
            for i in range(n):
                for _ in range(200):
                    g = rng.uniform(0.15, 0.85, size=2)
                    d = np.linalg.norm(g - blocks[i])
                    if not (0.15 <= d <= 0.3):
                        continue
                    if any(np.linalg.norm(g - o) < 2 * gr + 0.05 for o in goals):
                        continue
                    if any(np.linalg.norm(g - blocks[j]) < rb + gr for j in range(n) if j != i):
                        continue
                    goals.append(g)
                    break
                else:
                    ok = False
                    break
            if ok:
                break
        for _ in range(1000):
            robot = rng.uniform(0.05, 0.95, size=2)
            if all(np.linalg.norm(robot - b) >= R + 0.05 for b in blocks):
                break
        self.blocks, self.goals, self.robot = np.array(blocks), np.array(goals), robot

    # ------------------------------------------------------------------ obs
    def _obs(self) -> dict:
        o = {"step": self.t, "robot_x": float(self.robot[0]), "robot_y": float(self.robot[1])}
        if self.n_blocks == 1:
            o.update(block_x=float(self.blocks[0, 0]), block_y=float(self.blocks[0, 1]),
                     goal_x=float(self.goals[0, 0]), goal_y=float(self.goals[0, 1]))
        else:
            for i in range(self.n_blocks):
                o[f"block{i + 1}_x"] = float(self.blocks[i, 0])
                o[f"block{i + 1}_y"] = float(self.blocks[i, 1])
            for i in range(self.n_blocks):
                o[f"goal{i + 1}_x"] = float(self.goals[i, 0])
                o[f"goal{i + 1}_y"] = float(self.goals[i, 1])
        return o

    # backwards-compatible single-block views
    @property
    def block(self):
        return self.blocks[0]

    @property
    def goal(self):
        return self.goals[0]

    # ------------------------------------------------------------------ step
    def _knock(self):
        i = int(self.knock_rng.integers(self.n_blocks))
        R = self.robot_radius + self.block_radius
        for _ in range(1000):
            p = self.knock_rng.uniform(0.2, 0.8, size=2)
            if (np.linalg.norm(p - self.robot) >= R + 0.05
                    and np.linalg.norm(p - self.goals[i]) >= 0.2
                    and all(np.linalg.norm(p - self.blocks[j]) >= 2 * self.block_radius + 0.02
                            for j in range(self.n_blocks) if j != i)):
                break
        self.blocks[i] = p
        self.block_vel[i] = 0.0

    def step(self, action):
        a = self.clip_action(action)
        rr, rb = self.robot_radius, self.block_radius
        R = rr + rb
        if self.knock_at is not None and self.t == self.knock_at:
            self._knock()
        # block slide from earlier pushes
        self.blocks = np.clip(self.blocks + self.block_vel, rb, 1 - rb)
        self.block_vel *= self.slide_decay
        # robot motion and robot-block contact
        self.robot = np.clip(self.robot + a, rr, 1 - rr)
        for i in range(self.n_blocks):
            d = self.blocks[i] - self.robot
            dist = float(np.linalg.norm(d))
            if dist < R:
                n = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
                old = self.blocks[i].copy()
                self.blocks[i] = np.clip(self.blocks[i] + n * (R - dist), rb, 1 - rb)
                self.block_vel[i] = self.slide_keep * (self.blocks[i] - old)
        # block-block contact (only with several blocks)
        if self.n_blocks > 1:
            for _ in range(3):
                for i in range(self.n_blocks):
                    for j in range(i + 1, self.n_blocks):
                        d = self.blocks[j] - self.blocks[i]
                        dist = float(np.linalg.norm(d))
                        if dist < 2 * rb:
                            n = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
                            push = 0.5 * (2 * rb - dist) * n
                            self.blocks[i] = np.clip(self.blocks[i] - push, rb, 1 - rb)
                            self.blocks[j] = np.clip(self.blocks[j] + push, rb, 1 - rb)
        # a block pinned by a wall or another block: push the robot back out instead
        for i in range(self.n_blocks):
            d2 = self.blocks[i] - self.robot
            dist2 = float(np.linalg.norm(d2))
            if dist2 < R:
                n2 = d2 / dist2 if dist2 > 1e-9 else np.array([1.0, 0.0])
                self.robot = np.clip(self.blocks[i] - n2 * R, rr, 1 - rr)
        self.t += 1
        if self.knock_at is None:
            done = self.success() or self.t >= self.max_steps
        else:
            done = self.t >= self.max_steps
        dists = np.linalg.norm(self.goals - self.blocks, axis=1)
        return self._obs(), done, {"block_to_goal": float(dists.max())}

    def success(self) -> bool:
        return bool(np.all(np.linalg.norm(self.goals - self.blocks, axis=1) < self.goal_radius))

    def score(self) -> float:
        if self.success():
            return 1.0
        d = np.linalg.norm(self.goals - self.blocks, axis=1)
        inside = d < self.goal_radius
        prog = np.where(inside, 1.0, np.maximum(0.0, 1.0 - d / self.d0))
        return float(prog.mean())

    # ------------------------------------------------------------------ text
    def describe(self) -> str:
        if self.n_blocks == 1 and self.knock_at is None:
            return self._describe_single()
        n = self.n_blocks
        if n == 1:
            things = (f"- The block is a disc of radius {self.block_radius}. ")
            fields = "block_x, block_y, goal_x, goal_y"
            rule = f"the block centre is within {self.goal_radius} of the goal centre"
        else:
            things = (f"- There are {n} blocks, each a disc of radius {self.block_radius}, numbered "
                      f"1 to {n}. Block i belongs in goal i. Blocks push each other apart if they touch. ")
            fields = ", ".join(f"block{i}_x, block{i}_y" for i in range(1, n + 1)) + ", " + \
                ", ".join(f"goal{i}_x, goal{i}_y" for i in range(1, n + 1))
            rule = f"every block centre is within {self.goal_radius} of its own goal centre at the same time"
        knock = ""
        end = f"The episode ends on success or after {self.max_steps} steps."
        if self.knock_at is not None:
            what = "the block" if n == 1 else "one block"
            knock = (f"- Disturbance: once during the episode, at a step you are not told in advance, "
                     f"{what} is knocked to a random spot on the table.\n")
            end = (f"The episode always runs {self.max_steps} steps; success is judged at the last step, "
                   "so a block must still be in its goal at the end.")
        return (
            "Task: PUSH. A 2D table spans x in [0, 1] and y in [0, 1] (units: table widths; "
            "+x is right, +y is up).\n"
            f"- The robot is a disc of radius {self.robot_radius}. You control its velocity.\n"
            + things +
            "The robot cannot grab a block; it can only push it by moving into it. On contact the "
            "block is moved along the line from the robot centre to the block centre, so to push a "
            "block toward its goal the robot must be on the far side of the block from the goal and "
            "move toward the goal.\n"
            "- After a push a block slides a little further and stops quickly (friction).\n"
            "- Robot and blocks cannot leave the table.\n"
            + knock +
            f"Observation fields: step (int), robot_x, robot_y, {fields} (all positions are centres).\n"
            f"Action: (vx, vy) = robot displacement per step. If the speed sqrt(vx^2+vy^2) exceeds "
            f"{self.max_speed}, the action is scaled down to speed {self.max_speed}.\n"
            f"Success: {rule}. {end}"
        )

    def _describe_single(self) -> str:
        return (
            "Task: PUSH. A 2D table spans x in [0, 1] and y in [0, 1] (units: table widths; "
            "+x is right, +y is up).\n"
            f"- The robot is a disc of radius {self.robot_radius}. You control its velocity.\n"
            f"- The block is a disc of radius {self.block_radius}. The robot cannot grab it; it can only "
            "push it by moving into it. On contact the block is moved along the line from the robot "
            "centre to the block centre, so to push the block toward the goal the robot must be on "
            "the far side of the block from the goal and move toward the goal.\n"
            "- After a push the block slides a little further and stops quickly (friction).\n"
            "- Robot and block cannot leave the table.\n"
            "Observation fields: step (int), robot_x, robot_y, block_x, block_y, goal_x, goal_y "
            "(all positions are centres).\n"
            f"Action: (vx, vy) = robot displacement per step. If the speed sqrt(vx^2+vy^2) exceeds "
            f"{self.max_speed}, the action is scaled down to speed {self.max_speed}.\n"
            f"Success: the block centre is within {self.goal_radius} of the goal centre. "
            f"The episode ends on success or after {self.max_steps} steps."
        )
