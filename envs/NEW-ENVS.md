# New environments (not yet registered)

Five small-scale 2D envs that follow the `envs/base.py` contract. numpy only, deterministic given the seed, each episode runs in under 5 ms on a CPU. Each file has a `scripted_policy(obs)`. Scripted success is over seeds 0-99.

| File | Tests | Knobs (default) | Scripted success, easy | Scripted success, hard |
|---|---|---|---|---|
| `peg_slot.py` | precision: pass a peg through a slot without touching the wall, with sensor and actuator noise | `clearance` (0.02), `obs_noise` (0.002), `act_noise` (0.15) | 100% at clearance 0.04 | 27% at 0.005, 0% at 0.002 |
| `catch_ball.py` | thinking delay: catch a falling ball pushed by random wind | `delay_steps` (0) | 100% at delay 0 | 71% at 10, 42% at 20, 20% at 40 |
| `balance_pole.py` | thinking delay: cart-pole with random force kicks; action vx is the force, vy is ignored | `delay_steps` (0) | 100% at delay 0 to 6 | 5% at 7, 0% at 10 |
| `hidden_goal.py` | search: the goal is visible only within `view_radius`; needs memory of where it has looked | `view_radius` (0.15) | 100% at radius 0.3 | 33% at 0.05, 17% at 0.03 |
| `shell_game.py` | memory: a cue shows the right cup for 5 steps, then is hidden for `delay_steps` | `delay_steps` (5), `n_cups` (3) | 100% at delay 0 to 8 | 25% at 10 and 30 (guessing) |

Notes on the scripted policies:
- `catch_ball` and `balance_pole`: the scripted policy treats the old observation as current. It plays a controller that does not know it is slow (README question 17 asks whether planning ahead recovers the loss).
- `hidden_goal`: a lawnmower sweep with lanes 1.6 x `view_radius` apart; it keeps its plan between steps and resets at step 0.
- `shell_game`: remembers only its last 10 observations, so it fails once the cue falls out of that window (delay 9 or more).
- `peg_slot`: no memory, so it does not average out sensor noise.

Register them with these lines.

In `envs/__init__.py`:
```python
from .balance_pole import BalancePoleEnv
from .catch_ball import CatchBallEnv
from .hidden_goal import HiddenGoalEnv
from .peg_slot import PegSlotEnv
from .shell_game import ShellGameEnv

ENVS = {"push": PushEnv, "moving_target": MovingTargetEnv, "peg_slot": PegSlotEnv,
        "catch_ball": CatchBallEnv, "balance_pole": BalancePoleEnv,
        "hidden_goal": HiddenGoalEnv, "shell_game": ShellGameEnv}
```

In `harnesses/scripted.py`:
```python
from envs import balance_pole, catch_ball, hidden_goal, peg_slot, shell_game

POLICIES = {"push": push_policy, "moving_target": moving_target_policy,
            "peg_slot": peg_slot.scripted_policy, "catch_ball": catch_ball.scripted_policy,
            "balance_pole": balance_pole.scripted_policy,
            "hidden_goal": hidden_goal.scripted_policy, "shell_game": shell_game.scripted_policy}
```

`harnesses/run.py` passes `--delay-steps` only to `moving_target`. To sweep the new knobs from the command line, it needs that check widened to `catch_ball`, `balance_pole` and `shell_game`, plus `--clearance` and `--view-radius` options.
