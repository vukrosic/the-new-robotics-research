"""Hand: the 24-joint Shadow hand (Gymnasium-Robotics HandManipulateBlockRotateZ-v1) must turn a block in its palm
to a random target angle."""
import gymnasium as gym
import numpy as np

from speedruns.tasks.kitchen import compat  # noqa: F401  (mujoco 4.x fix for gymnasium-robotics 1.4.2)
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

NAME = "hand"
ENV_ID = "HandManipulateBlockRotateZ-v1"
VERSION = 1
SUCCESS_RAD = 0.1          # rad, block angle to target at the last step
STEPS = 100
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use
TASK_ENV_FILE = True       # rerun.py writes task_env.py into the method's working folder

TEXT = f"""Task: turn a block in a robot hand.
Simulator: MuJoCo through Gymnasium-Robotics. Build the environment with `from task_env import make_env; env = make_env()`
(task_env.py is in the working folder; it is `gymnasium.make("{ENV_ID}")` plus progress bookkeeping).
numpy, torch, mujoco, gymnasium and gymnasium_robotics are installed.
A Shadow Dexterous Hand (24 joints, 20 actuators: wrist, 4 fingers, thumb) holds a cube of side 5 cm on its open palm,
palm up. It must rotate the cube about the vertical (z) axis to a target angle without dropping it.
Each episode: env.reset(seed=s) puts the cube on the palm and draws a target angle about z uniformly in [-pi, pi].
{STEPS} steps of 0.04 s ({STEPS * 0.04:.0f} s). Positions in metres, rotations as quaternions (w, x, y, z).
Observation: a dict.
  obs["observation"], 61 floats:
    [0:24] hand joint angles (rad)   [24:48] hand joint velocities
    [48:51] cube linear velocity   [51:54] cube angular velocity
    [54:57] cube position   [57:61] cube orientation quaternion
  obs["achieved_goal"]: cube position (3) + quaternion (4)
  obs["desired_goal"]: target position (3, ignored in this task) + target quaternion (4)
Action: 20 floats in [-1, 1] (clipped): absolute position targets for the 20 actuators, -1 and 1 being each
actuator's joint limits (env.unwrapped.model.actuator_ctrlrange has them in rad). Actuator order:
  WRJ1, WRJ0, FFJ3, FFJ2, FFJ1, MFJ3, MFJ2, MFJ1, RFJ3, RFJ2, RFJ1, LFJ4, LFJ3, LFJ2, LFJ1, THJ4, THJ3, THJ2, THJ1, THJ0
  (WR wrist, FF first finger, MF middle, RF ring, LF little, TH thumb; the last joint of FF/MF/RF/LF is coupled).
Success: the angle between the cube's orientation and the target is below {SUCCESS_RAD} rad at the last ({STEPS}th) step
(env.unwrapped._is_success(achieved_goal, desired_goal) computes it).
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.04 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is all zeros).
reset() runs on the same clock (the simulation steps with zero action while it runs), so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 20 floats   (obs is the dict above)
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class Bookkeeping(gym.Wrapper):
    """Records the angle to the target at the start, for the progress score."""

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.a0 = self.angle(obs)
        return obs, info

    def angle(self, obs):
        _, d_rot = self.env.unwrapped._goal_distance(obs["achieved_goal"], obs["desired_goal"])
        return float(d_rot)


def make_env(**kw):  # kw goes to gym.make (render_mode for GIFs)
    return Bookkeeping(gym.make(ENV_ID, max_episode_steps=STEPS, **kw))


def episode_success(env, obs) -> bool:
    return env.angle(obs) < SUCCESS_RAD


def episode_progress(env, obs) -> float:
    """1 - final angle / starting angle, clipped to [0, 1]; 0 if the cube fell off the palm."""
    if obs["achieved_goal"][2] < 0.10:   # cube starts at z = 0.17 on the palm
        return 0.0
    return float(np.clip(1 - env.angle(obs) / max(env.a0, 1e-6), 0, 1))
