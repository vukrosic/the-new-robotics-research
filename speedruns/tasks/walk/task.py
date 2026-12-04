"""Walk: a one-legged hopper (MuJoCo Hopper-v5) must hop forward without falling."""
import gymnasium as gym
import numpy as np

NAME = "walk"
ENV_ID = "Hopper-v5"
DISTANCE = 2.0             # metres the torso must move forward by the end of the episode
STEPS = 1000
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use
TASK_ENV_FILE = True       # rerun.py writes task_env.py into the method's working folder

TEXT = f"""Task: walk.
Simulator: MuJoCo through Gymnasium. Build the environment with `from task_env import make_env; env = make_env()`
(task_env.py is in the working folder; it is `gymnasium.make("{ENV_ID}")` plus success bookkeeping, so
`gymnasium.make("{ENV_ID}")` behaves the same). numpy, torch and mujoco are installed.
A planar one-legged hopper (torso, thigh, leg, foot; 3 hinge joints) must hop forward (+x) and stay up.
Each episode: env.reset(seed=s) starts it standing with small random noise. Up to {STEPS} steps of 0.008 s (8 s).
The episode ends early when the hopper falls ("unhealthy"): torso height z <= 0.7 m, |torso angle| >= 0.2 rad,
or any observation entry with absolute value >= 100.
Observation, 11 floats:
  [0] torso height z (m)   [1] torso angle (rad)   [2:5] thigh, leg, foot joint angles (rad)
  [5] torso x velocity (m/s)   [6] torso z velocity   [7] torso angular velocity   [8:11] thigh, leg, foot joint velocities
  (velocities clipped to [-10, 10]; the torso x position is not in the observation, info["x_position"] has it)
Action: 3 joint torques (thigh, leg, foot), each in [-1, 1] (clipped).
Env reward per step: x velocity + 1 for not having fallen - 0.001 * |action|^2.
Success: after all {STEPS} steps with no fall, the torso x position is at least {DISTANCE} m ahead of where it started
(an average speed of 0.25 m/s or more).
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.008 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero torque).
reset() runs on the same clock (the simulation steps with zero torque while it runs), so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 3 floats
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class Bookkeeping(gym.Wrapper):
    """Records the start x, the last x and whether the hopper fell."""

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.x0 = self.x = float(self.env.unwrapped.data.qpos[0])
        self.fell = False
        self.steps_alive = 0
        return obs, info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.x = float(self.env.unwrapped.data.qpos[0])
        self.fell = self.fell or bool(term)
        self.steps_alive += 0 if self.fell else 1
        return obs, r, term, trunc, info


def make_env(**kw):  # kw goes to gym.make (render_mode for GIFs)
    return Bookkeeping(gym.make(ENV_ID, max_episode_steps=STEPS, **kw))


def episode_success(env, obs) -> bool:
    return (not env.fell) and env.x - env.x0 >= DISTANCE


def episode_progress(env, obs) -> float:
    """Half for the fraction of the episode before falling, half for the fraction of the 2 m covered."""
    return 0.5 * env.steps_alive / STEPS + 0.5 * float(np.clip((env.x - env.x0) / DISTANCE, 0, 1))


def is_success(obs) -> bool:  # the hopper's x is not in obs; success needs the episode, see episode_success
    raise NotImplementedError("walk success depends on the whole episode: use episode_success(env, obs)")
