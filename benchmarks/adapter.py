"""Base class that makes a big benchmark env look like the repo's small envs.

The harnesses in harnesses/ only need this contract (see envs/base.py):
    obs = env.reset(seed); obs, done, info = env.step(action)
    env.success(), env.score(), env.describe(), env.obs_to_text(obs)
    env.max_steps, env.max_speed, env.tag()

Big benchmarks differ from the 2D envs in two ways:
  1. Observations hold camera images. obs_to_text() keeps numbers (robot state, object poses
     if the benchmark exposes them) and drops images. An image-reading harness is a TODO.
  2. Actions are 7-D (xyz delta, rotation, gripper) or joint targets, not (vx, vy).
     map_action() turns what the harness sends into the benchmark's action.

Each benchmarks/<name>/run.py subclasses BenchEnv and fills the TODOs.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BenchEnv:
    name = "bench"
    max_steps = 300
    max_speed = 1.0          # harness prompts mention it; set to the benchmark's action limit
    action_dim = 7

    def __init__(self, task: str):
        self.task = task
        self._success = False

    # --- the part each benchmark fills in -------------------------------------------
    def reset(self, seed: int) -> dict:
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    # --- shared defaults ---------------------------------------------------------------
    def success(self) -> bool:
        return bool(self._success)

    def score(self) -> float:
        return 1.0 if self.success() else 0.0

    def tag(self) -> str:
        return f"{self.name}:{self.task}"

    def obs_to_text(self, obs: dict) -> str:
        """Numbers only. Arrays longer than 32 values (images) are summarized by shape."""
        parts = []
        for k, v in obs.items():
            a = np.asarray(v) if not isinstance(v, str) else None
            if a is None:
                parts.append(f"{k}={v}")
            elif a.size > 32:
                parts.append(f"{k}=<array {tuple(a.shape)} omitted>")
            elif a.size == 1:
                parts.append(f"{k}={float(a):.4f}")
            else:
                parts.append(f"{k}=[{', '.join(f'{x:.4f}' for x in a.reshape(-1))}]")
        return ", ".join(parts)

    def map_action(self, action) -> np.ndarray:
        """Harness action -> benchmark action.

        A 2-vector (vx, vy) from the current harnesses moves the end effector in x, y and
        keeps z, rotation and gripper at zero. A full action_dim vector passes through.
        TODO per benchmark: a harness that sends all 7 values (or calls skills).
        """
        a = np.asarray(action, dtype=float).reshape(-1)
        out = np.zeros(self.action_dim)
        n = min(a.size, self.action_dim)
        out[:n] = a[:n]
        return np.clip(out, -self.max_speed, self.max_speed)


def run_harness(env, harness_name: str, backend_name: str, episodes: int, model: str = "haiku"):
    """Run one harness from harnesses/ on a BenchEnv. Mirrors harnesses/run.py."""
    from harnesses.backends import make_backend
    from harnesses.run import build_harness

    class _Args:  # build_harness reads decide_every only
        decide_every = 20

    h = build_harness(harness_name, _Args())
    backend = make_backend(backend_name, harness_name, env.tag(), model=model) if h.needs_llm else None
    rows = h.run(env, list(range(episodes)), backend)
    ok = sum(r["success"] for r in rows)
    print(f"{harness_name} on {env.tag()}: {ok}/{len(rows)} successes")
    return rows


def main_stub(make_env, default_task: str, install_hint: str):
    """Shared CLI for run.py stubs. --dry-run (default) prints the plan and touches nothing."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=default_task)
    p.add_argument("--harness", default="llm_every_step",
                   choices=["llm_every_step", "llm_writes_code"])
    p.add_argument("--backend", default="claude_cli", help="claude_cli, codex_cli or command")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--go", action="store_true", help="actually run (needs the benchmark installed)")
    a = p.parse_args()
    if not a.go:
        print(f"Dry run. Would run {a.harness} ({a.backend}) on task {a.task!r} for "
              f"{a.episodes} episodes. Add --go to run. Install first: {install_hint}")
        return
    run_harness(make_env(a.task), a.harness, a.backend, a.episodes)
