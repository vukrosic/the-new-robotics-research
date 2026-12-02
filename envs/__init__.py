from .base import Env
from .balance_pole import BalancePoleEnv
from .catch_ball import CatchBallEnv
from .hidden_goal import HiddenGoalEnv
from .moving_target import MovingTargetEnv
from .peg_slot import PegSlotEnv
from .push import PushEnv
from .shell_game import ShellGameEnv

ENVS = {"push": PushEnv, "moving_target": MovingTargetEnv, "peg_slot": PegSlotEnv,
        "catch_ball": CatchBallEnv, "balance_pole": BalancePoleEnv,
        "hidden_goal": HiddenGoalEnv, "shell_game": ShellGameEnv}

# Envs with recorded LLM replays; "--env all" means these.
CORE = ["push", "moving_target"]


def make(name: str, **kwargs) -> Env:
    """Create an environment by name, e.g. "push" or "catch_ball"."""
    if name not in ENVS:
        raise ValueError(f"unknown env {name!r}; choose from {sorted(ENVS)}")
    return ENVS[name](**kwargs)
