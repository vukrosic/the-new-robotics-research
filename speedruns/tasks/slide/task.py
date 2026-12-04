"""Slide: the Fetch arm (Gymnasium-Robotics FetchSlide-v4) must hit a puck so it slides to a goal it cannot reach."""
import gymnasium as gym
import numpy as np

from speedruns.tasks.kitchen import compat  # noqa: F401  (mujoco 4.x fix for gymnasium-robotics 1.4.2)
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

NAME = "slide"
ENV_ID = "FetchSlide-v4"
VERSION = 1
SUCCESS_DIST = 0.05        # metres, puck centre to goal at the last step
STEPS = 50
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use
TASK_ENV_FILE = True       # rerun.py writes task_env.py into the method's working folder

TEXT = f"""Task: slide a puck to a goal.
Simulator: MuJoCo through Gymnasium-Robotics. Build the environment with `from task_env import make_env; env = make_env()`
(task_env.py is in the working folder; it is `gymnasium.make("{ENV_ID}")` plus progress bookkeeping).
numpy, torch, mujoco, gymnasium and gymnasium_robotics are installed.
A Fetch robot arm stands at a long low-friction table. Its gripper is locked closed. A puck lies on the table near the
arm; the goal is a spot on the table farther away, usually out of the arm's reach, so the arm must hit or push the
puck at the right speed and direction and let it slide. The puck's friction is not given: find it out on design seeds.
Each episode: env.reset(seed=s) places the puck within 0.1 m of its home spot and the goal within 0.3 m of a spot 0.4 m
farther along +x. {STEPS} steps of 0.04 s ({STEPS * 0.04:.0f} s). All positions are world coordinates in metres.
Observation: a dict.
  obs["observation"], 25 floats:
    [0:3] gripper position   [3:6] puck position   [6:9] puck minus gripper
    [9:11] gripper finger positions (fixed here)   [11:14] puck rotation (Euler angles, rad)
    [14:17] puck velocity minus gripper velocity, in metres per step (velocity x 0.04 s)
    [17:20] puck angular velocity x 0.04 s   [20:23] gripper velocity in metres per step   [23:25] finger velocities
  obs["achieved_goal"]: puck position (3)   obs["desired_goal"]: goal position (3)
Action: 4 floats in [-1, 1] (clipped). [0:3] move the gripper target by up to 0.05 m per step in x, y, z
(1.0 = 0.05 m); [3] gripper, ignored (locked).
Success: the puck centre is within {SUCCESS_DIST} m of the goal at the last ({STEPS}th) step.
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.04 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero).
reset() runs on the same clock (the simulation steps with zero action while it runs), so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 4 floats   (obs is the dict above)
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class Bookkeeping(gym.Wrapper):
    """Records the puck-to-goal distance at the start, for the progress score."""

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.d0 = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        return obs, info


def make_env(**kw):  # kw goes to gym.make (render_mode for GIFs)
    return Bookkeeping(gym.make(ENV_ID, max_episode_steps=STEPS, **kw))


def is_success(obs) -> bool:
    return float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])) < SUCCESS_DIST


def episode_progress(env, obs) -> float:
    """1 - final distance / starting distance, clipped to [0, 1]: 1 = on the goal, 0 = no closer than at the start."""
    d = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    return float(np.clip(1 - d / max(env.d0, 1e-6), 0, 1))
