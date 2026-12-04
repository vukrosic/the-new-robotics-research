"""Ant: the four-legged MuJoCo Ant (Ant-v5) must walk 10 m forward in 50 s without flipping over."""
import gymnasium as gym
import numpy as np

NAME = "ant"
ENV_ID = "Ant-v5"
VERSION = 1
DISTANCE = 10.0            # metres the torso must move along +x by the end of the episode
STEPS = 1000
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use
TASK_ENV_FILE = True       # rerun.py writes task_env.py into the method's working folder

TEXT = f"""Task: walk with four legs.
Simulator: MuJoCo through Gymnasium. Build the environment with `from task_env import make_env; env = make_env()`
(task_env.py is in the working folder; it is `gymnasium.make("{ENV_ID}", include_cfrc_ext_in_observation=False)` plus
success bookkeeping, so that call behaves the same). numpy, torch and mujoco are installed.
A 3D four-legged robot (a torso ball with 4 legs; each leg has a hip joint that swings it sideways and an ankle joint
that lifts it) must walk forward along +x and stay up.
Each episode: env.reset(seed=s) starts it standing with small random noise. Up to {STEPS} steps of 0.05 s ({STEPS * 0.05:.0f} s).
The episode ends early when the robot is "unhealthy": torso height z outside [0.2, 1.0] m (it flipped or jumped)
or any state value is not finite.
Observation, 27 floats (torso x, y are not included; info["x_position"] has x):
  [0] torso height z (m)   [1:5] torso orientation quaternion (w, x, y, z)
  [5:13] joint angles in this order: hip_1, ankle_1, hip_2, ankle_2, hip_3, ankle_3, hip_4, ankle_4 (rad)
  [13:16] torso velocity x, y, z (m/s)   [16:19] torso angular velocity (rad/s)   [19:27] joint velocities, same order
Action: 8 joint torques, each in [-1, 1] (clipped, gear 150). Careful: the action order is
  hip_4, ankle_4, hip_1, ankle_1, hip_2, ankle_2, hip_3, ankle_3 (not the observation order).
Env reward per step: x velocity + 1 for staying healthy - 0.5 * |action|^2 - a small contact cost (you may ignore it).
Success: after all {STEPS} steps with no early end, the torso x position is at least {DISTANCE} m ahead of where it started
(an average speed of 0.2 m/s or more).
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.05 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero torque).
reset() runs on the same clock (the simulation steps with zero torque while it runs), so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 8 floats
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class Bookkeeping(gym.Wrapper):
    """Records the start x, the last x and whether the ant fell."""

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
    return Bookkeeping(gym.make(ENV_ID, max_episode_steps=STEPS, include_cfrc_ext_in_observation=False, **kw))


def episode_success(env, obs) -> bool:
    return (not env.fell) and env.x - env.x0 >= DISTANCE


def episode_progress(env, obs) -> float:
    """Half for the fraction of the episode before falling, half for the fraction of the 10 m covered."""
    return 0.5 * env.steps_alive / STEPS + 0.5 * float(np.clip((env.x - env.x0) / DISTANCE, 0, 1))


def is_success(obs) -> bool:  # torso x is not in obs; success needs the episode, see episode_success
    raise NotImplementedError("ant success depends on the whole episode: use episode_success(env, obs)")
