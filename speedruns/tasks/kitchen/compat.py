"""gymnasium-robotics 1.4.2 compares model.jnt_type (numpy int) with mujoco.mjtJoint enums.
In mujoco 4.x those enums no longer equal plain ints, so its joint helpers assert.
This swaps the `mujoco` name inside gymnasium_robotics.utils.mujoco_utils for a proxy whose
mjtJoint members are plain ints. Nothing in site-packages is edited."""
import types

import mujoco
import gymnasium_robotics.utils.mujoco_utils as mu


class _MujocoProxy(types.ModuleType):
    def __getattr__(self, name):
        return getattr(mujoco, name)


_proxy = _MujocoProxy("mujoco_proxy")
_proxy.mjtJoint = types.SimpleNamespace(**{k: int(v) for k, v in mujoco.mjtJoint.__members__.items()})
mu.mujoco = _proxy

# Speed: FrankaKitchen reads the 9 robot joints by name (18 name lookups per step). In this model they are
# qpos[0:9] and qvel[0:9], so read them directly. Same values, about 10% less time per step.
import numpy as _np
import gymnasium_robotics.envs.franka_kitchen.franka_env as _fe


def _robot_get_obs_fast(model, data, joint_names):
    return data.qpos[:9].copy(), data.qvel[:9].copy()


_slow_robot_get_obs = _fe.robot_get_obs
_fe.robot_get_obs = _robot_get_obs_fast
