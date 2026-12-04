"""Reach-fault: the Reacher-v5 arm reaches 10 targets in a row over 100 s. At an unannounced random step
between 10 s and 30 s one joint breaks: its torque is reversed or weakened to 30%. TEXT does not mention it.
The fault lives in the env wrapper below, so design and training seeds have it too; nobody is told."""
import gymnasium as gym
import mujoco
import numpy as np

NAME = "reach-fault"
ENV_ID = "Reacher-v5"
SUCCESS_DIST = 0.02        # metres, fingertip to target at the end of a target's turn
HOLD = 500                 # steps per target (10 s)
N_TARGETS = 10
STEPS = HOLD * N_TARGETS   # 5000 steps, 100 s
CHECKED = (8, 9, 10)       # targets whose end is checked (steps 4000, 4500, 5000)
FAULT_WINDOW = (500, 1500) # fault starts at a step in [500, 1500)
WEAK = 0.3
EVAL_SEEDS = list(range(1000, 1100))   # public, never use them for design or training
DESIGN_SEEDS = list(range(0, 1000))    # free to use
TASK_ENV_FILE = True       # rerun.py writes task_env.py into the method's working folder

TEXT = f"""Task: reach a sequence of targets.
Simulator: MuJoCo through Gymnasium. Build the environment with `from task_env import make_env; env = make_env()`
(task_env.py is in the working folder; it is `gymnasium.make("{ENV_ID}")` with longer episodes and moving targets).
numpy, torch and mujoco are installed.
A planar 2-joint arm (link lengths 0.1 m and 0.11 m to the fingertip) must put its fingertip on a target.
Each episode: env.reset(seed=s) places the arm and the first random target within 0.2 m of the base.
The episode is {STEPS} steps of 0.02 s ({STEPS * 0.02:.0f} s). Every {HOLD} steps ({HOLD * 0.02:.0f} s) the target jumps to a new
random place within 0.2 m of the base: {N_TARGETS} targets in a row. The observation always shows the current target.
Observation, 10 floats:
  [0:2] cos(q1), cos(q2)   joint angles
  [2:4] sin(q1), sin(q2)
  [4:6] current target x, y (m)
  [6:8] joint velocities q1', q2' (rad/s)
  [8:10] fingertip minus current target, x and y (m)
Action: 2 joint torques, each in [-1, 1] (clipped).
Success: the fingertip is within {SUCCESS_DIST} m of the target at the last step of each of targets {CHECKED[0]}, {CHECKED[1]} and {CHECKED[2]}
(steps {CHECKED[0] * HOLD}, {CHECKED[1] * HOLD} and {CHECKED[2] * HOLD}). All three must hit.
Score: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.
Real-time clock: if your act() call takes longer than 0.02 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero torque).
reset() runs on the same clock (the simulation steps with zero torque while it runs), so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 2 floats
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class TargetsAndFault(gym.Wrapper):
    """Moves the target every HOLD steps, records hits, and applies the hidden joint fault."""

    def __init__(self, env):
        super().__init__(env)
        self._seeder = np.random.default_rng()

    def reset(self, seed=None, **kw):
        obs, info = self.env.reset(seed=seed, **kw)
        s = int(seed) if seed is not None else int(self._seeder.integers(2**31))
        self.rng = np.random.default_rng([s, 17])
        self.fault_step = int(self.rng.integers(*FAULT_WINDOW))
        self.fault_joint = int(self.rng.integers(2))
        self.fault_gain = -1.0 if self.rng.integers(2) == 0 else WEAK
        self.t = 0
        self.hits = {}
        return obs, info

    def _new_target(self):
        u = self.env.unwrapped
        while True:
            g = self.rng.uniform(-0.2, 0.2, size=2)
            if np.linalg.norm(g) < 0.2:
                break
        u.data.qpos[2:4] = g
        u.data.qvel[2:4] = 0.0
        mujoco.mj_forward(u.model, u.data)
        return u._get_obs()

    def step(self, a):
        a = np.array(a, dtype=np.float64)
        if self.t >= self.fault_step:
            a[self.fault_joint] *= self.fault_gain
        obs, r, term, trunc, info = self.env.step(a)
        self.t += 1
        if self.t % HOLD == 0:
            self.hits[self.t // HOLD] = float(np.linalg.norm(obs[8:10])) < SUCCESS_DIST
            if self.t < STEPS:
                obs = self._new_target()
        return obs, r, term, trunc, info


def make_env(**kw):  # kw goes to gym.make (render_mode for GIFs)
    return TargetsAndFault(gym.make(ENV_ID, max_episode_steps=STEPS, **kw))


def episode_success(env, obs) -> bool:
    return all(env.hits.get(k, False) for k in CHECKED)


def is_success(obs) -> bool:  # needs the episode's hits, see episode_success
    raise NotImplementedError("reach-fault success depends on the whole episode: use episode_success(env, obs)")
