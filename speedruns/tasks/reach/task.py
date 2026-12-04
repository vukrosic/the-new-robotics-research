"""Reach: a 2-joint arm (MuJoCo Reacher-v5) must put its fingertip on a random target."""
import numpy as np

NAME = "reach"
ENV_ID = "Reacher-v5"
SUCCESS_DIST = 0.02        # metres, fingertip to target at the last step
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use

TEXT = f"""Task: reach.
Simulator: MuJoCo through Gymnasium, `gymnasium.make("{ENV_ID}")` (installed; numpy, torch, mujoco also available).
A planar 2-joint arm (link lengths 0.1 m and 0.11 m to the fingertip) must move its fingertip onto a target.
Each episode: env.reset(seed=s) places the arm and a random target within 0.2 m of the base. 50 steps, 0.02 s each (1 s total).
Observation, 10 floats:
  [0:2] cos(q1), cos(q2)   joint angles
  [2:4] sin(q1), sin(q2)
  [4:6] target x, y (m)
  [6:8] joint velocities q1', q2' (rad/s)
  [8:10] fingertip minus target, x and y (m)
Action: 2 joint torques, each in [-1, 1] (clipped).
Success: fingertip within {SUCCESS_DIST} m of the target at the last (50th) step.
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.02 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero torque).
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 2 floats
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


def make_env(**kw):  # kw goes to gym.make (render_mode for GIFs)
    import gymnasium as gym
    return gym.make(ENV_ID, **kw)


def is_success(obs) -> bool:
    return float(np.linalg.norm(obs[8:10])) < SUCCESS_DIST
