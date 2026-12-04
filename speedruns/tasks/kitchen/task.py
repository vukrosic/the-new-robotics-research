"""Kitchen: a Franka Panda arm in a kitchen (Gymnasium-Robotics FrankaKitchen-v1) must finish 4 chores
named per episode, drawn from 7 (open the microwave, move the kettle, flip the light switch, ...)."""
import gymnasium as gym
import numpy as np

from speedruns.tasks.kitchen import compat  # noqa: F401  (mujoco 4.x fix for gymnasium-robotics 1.4.2)
import gymnasium_robotics
from gymnasium_robotics.envs.franka_kitchen.kitchen_env import BONUS_THRESH, OBS_ELEMENT_GOALS, OBS_ELEMENT_INDICES

gym.register_envs(gymnasium_robotics)

NAME = "kitchen"
VERSION = 2   # v1: same start every seed. v2: random start (robot pose, kettle place, half-open doors and knobs)
ENV_ID = "FrankaKitchen-v1"
CHORES = list(OBS_ELEMENT_GOALS)        # 7 chores
N_CHORES = 4                            # per episode
STEPS = 400                             # 0.08 s each: 32 s
DT = 0.08
PHYSICS_DT = 0.004   # Gymnasium-Robotics default 0.002 x 40 substeps; 0.004 x 20 keeps the 0.08 s step, 1.8x faster
SUBSTEPS = 20
ARM_NOISE = 0.1          # rad, uniform, per arm joint
KETTLE_SHIFT = 0.04      # m, uniform, kettle x and y
PARTIAL_MAX = 0.5        # a partly moved object starts up to this fraction of the way to its goal
EVAL_SEEDS = list(range(1000, 1100))
DESIGN_SEEDS = list(range(0, 1000))
TASK_ENV_FILE = True

_goal_lines = "\n".join(
    f"  {c!r:16} qpos {list(OBS_ELEMENT_INDICES[c])} -> {np.round(OBS_ELEMENT_GOALS[c], 2).tolist()}" for c in CHORES)

TEXT = f"""Task: kitchen.
Simulator: MuJoCo through Gymnasium-Robotics ({ENV_ID}). Build the environment with
`from task_env import make_env; env = make_env()` (task_env.py is in the working folder). numpy, torch, mujoco,
gymnasium and gymnasium_robotics are installed. `env.unwrapped.model` and `env.unwrapped.data` are the MuJoCo
model and data (you may use them for kinematics or planning on your own copy of the env; the policy only gets obs).
Scene: a 7-joint Franka Panda arm with a 2-finger gripper stands in a kitchen with an oven (4 burner knobs),
a light switch, a sliding cabinet door, a hinged cabinet (2 doors), a microwave and a kettle on the stove.
Each episode names {N_CHORES} different chores out of these {len(CHORES)}, in a random order drawn from the seed:
{", ".join(CHORES)}.
The robot must do all {N_CHORES}, in any order, within {STEPS} steps of 0.08 s ({STEPS * 0.08:.0f} s).
A chore counts as done the first time its objects are within {BONUS_THRESH} (Euclidean norm) of its goal state
(full-model qpos indices -> goal values):
{_goal_lines}
The episode ends early once all {N_CHORES} named chores are done. Undoing a chore later does not undo it.
Observation: a dict
  obs["observation"]: 59 floats = robot joint positions (9: 7 arm joints, 2 fingers), robot joint velocities (9),
     object positions qpos[9:30] (21), object velocities qvel[9:29] (20); full-model qpos index i is observation[i + 9].
     Small uniform noise is added (robot 1%, objects 0.05% of each range).
  obs["goal"]: tuple of the {N_CHORES} chore names for this episode.
The start state changes with the seed: the 7 arm joints start up to {ARM_NOISE} rad from the home pose, the kettle
up to {KETTLE_SHIFT * 100:.0f} cm from its place in x and y, and each door, knob and switch has a 50% chance to start partly
moved toward its goal (never within {BONUS_THRESH + 0.1:.1f} of it). Everything is in the observation.
Action: 9 joint velocity commands in [-1, 1] rad/s (7 arm joints, then the 2 fingers; positive finger velocity opens).
MuJoCo sites useful for kinematics: 'end_effector', 'knob1_site'..'knob4_site', 'light_site', 'slide_site',
'hinge_site1', 'hinge_site2', 'microhandle_site', 'kettle_site'.
Success: all {N_CHORES} named chores done before step {STEPS}. Score: success rate over 100 eval seeds.
Progress (shown too): the mean fraction of named chores done. Seeds 0-999 are free for design and training.
Physics: MuJoCo timestep {PHYSICS_DT} s, {SUBSTEPS} substeps per 0.08 s step (Gymnasium-Robotics' default is 0.002 s x 40).
Real-time clock: if your act() call takes longer than 0.08 s, the simulation keeps running with your previous action
for the elapsed time before your new action applies (the first action before any act() returns is zero velocity).
reset() runs on the same clock, so do any slow work in setup or before.
Deliverable: a file `policy.py` in the working folder with
  def act(obs) -> sequence of 9 floats
  optional def reset()  (called at the start of each episode)
  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)
policy.py may load other files from the working folder (use paths relative to its own location).
"""


class Chores(gym.Wrapper):
    """Draws the episode's chores from the seed, adds them to the observation, tracks which are done."""

    def __init__(self, env):
        super().__init__(env)
        self.goal, self.done_set = (), set()

    def _obs(self, obs):
        return {"observation": obs["observation"].copy(), "goal": self.goal}

    def reset(self, *, seed=None, **kw):
        obs, info = self.env.reset(seed=seed, **kw)
        rng = np.random.default_rng(seed)
        self.goal = tuple(CHORES[i] for i in rng.choice(len(CHORES), N_CHORES, replace=False))
        self.done_set = set()
        obs = randomize_start(self.env.unwrapped, rng)
        return self._obs(obs), info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.done_set |= set(info["step_task_completions"]) & set(self.goal)
        term = term or len(self.done_set) == N_CHORES
        return self._obs(obs), len(self.done_set), term, trunc, info


def randomize_start(u, rng):
    """Random start drawn from the seed: arm pose, kettle place, partly moved doors and knobs. Returns the new obs."""
    import mujoco
    q = u.data.qpos
    q[:7] += rng.uniform(-ARM_NOISE, ARM_NOISE, 7)
    q[23:25] += rng.uniform(-KETTLE_SHIFT, KETTLE_SHIFT, 2)
    for c in CHORES:
        if c == "kettle":
            continue
        idx, g = OBS_ELEMENT_INDICES[c], OBS_ELEMENT_GOALS[c]
        d = np.linalg.norm(g - q[idx])
        fmax = min(PARTIAL_MAX, 1 - (BONUS_THRESH + 0.1) / d) if d > 0 else 0
        f = rng.uniform(0, fmax) if (fmax > 0 and rng.random() < 0.5) else 0.0
        q[idx] = q[idx] + f * (g - q[idx])
    u.data.qvel[:] = 0
    u.data.ctrl[:9] = q[:9]
    mujoco.mj_forward(u.model, u.data)
    return u._get_obs(u.robot_env._get_obs())


def make_env(variant=None, **kw):
    """variant: name of a hidden surprise (speedruns/hidden/kitchen.py, not public), for the General table."""
    env = gym.make(ENV_ID, tasks_to_complete=CHORES, terminate_on_tasks_completed=False,
                   remove_task_when_completed=False, max_episode_steps=STEPS, disable_env_checker=True, **kw)
    env.unwrapped.model.opt.timestep = PHYSICS_DT
    env.unwrapped.robot_env.frame_skip = SUBSTEPS
    if variant is not None:
        from speedruns.hidden.kitchen import VARIANTS
        VARIANTS[variant](env.unwrapped.model)
    return Chores(env)


def surprise_variants():
    """Names of the hidden surprises, or [] when speedruns/hidden/ is not present (public checkouts)."""
    try:
        from speedruns.hidden.kitchen import VARIANTS
    except ImportError:
        return []
    return list(VARIANTS)


def episode_success(env, obs) -> bool:
    return len(env.done_set) == N_CHORES


def episode_progress(env, obs) -> float:
    return len(env.done_set) / N_CHORES
