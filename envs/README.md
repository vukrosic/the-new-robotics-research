# envs

Small-scale 2D robot tasks. numpy only. Each episode is deterministic given its seed.

- `base.py`: the shared `Env` class and action clipping (speed limit on the (vx, vy) vector).
- `push.py`: `PushEnv`. A disc robot pushes a disc block into a goal circle on a [0, 1] x [0, 1] table. 200 steps. Options: `n_blocks` (1, 2, 4; each block has its own goal) and `knock_at` (one block jumps to a random spot at that step; the episode then always runs 200 steps).
- `moving_target.py`: `MovingTargetEnv`. Stay within 0.06 of a target moving at 85% of the robot's max speed. Score = fraction of the last 150 steps that are close. Success = score >= 0.5. Options: `target_speed` (multiple of the robot's max speed, default 0.85), `knock_at` (the target jumps once), `delay_steps` (the observation is that many steps old).
- `__init__.py`: `make(name, **options)` for `"push"` and `"moving_target"`, e.g. `make("push", n_blocks=4)`. On the command line: `--env-kw n_blocks=4`.
- Defaults reproduce the original tasks exactly, so old replays still match. `env.tag()` names a non-default setting (e.g. `n_blocks=4`).

The contract every env follows:
- `reset(seed) -> obs` (a dict of floats), `step((vx, vy)) -> (obs, done, info)`.
- `success() -> bool`, `score() -> float` in [0, 1], `max_steps`.
- `describe() -> str`: the full task in plain text for an LLM (world size, units, obs fields, action format, success rule).
- `obs_to_text(obs) -> str`.

To add an env: subclass `Env` in a new file, implement the methods above, register the class in `ENVS` in `__init__.py`, and add a policy for it to `POLICIES` in `harnesses/scripted.py`. If an LLM harness should run on it, record a replay with `--record`.
