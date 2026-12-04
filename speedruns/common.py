"""Shared pieces: load a task, load a policy, evaluate it with a real-time clock."""
import importlib
import importlib.util
import contextlib
import os
import signal
import sys
import time

import numpy as np


@contextlib.contextmanager
def time_limit(seconds):
    """Raise TimeoutError if the block runs longer than `seconds` (main thread only)."""
    def _raise(*_):
        raise TimeoutError(f"took longer than {seconds} s")
    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def design_check(task, workdir, n_seeds, limit_s=60, setup_limit_s=5, clock="real"):
    """Program-style design check: evaluate on design seeds within limit_s, and reject a policy whose
    setup() takes longer than setup_limit_s (setup may not learn or search). Returns (result, feedback)."""
    try:
        with time_limit(limit_s):
            r = evaluate(task, workdir, task.DESIGN_SEEDS[:n_seeds], clock=clock)
    except TimeoutError:
        return {"score": 0.0}, (f"The check on {n_seeds} design seeds took longer than {limit_s} s, so it counts as 0. "
                                "Do not learn, search or simulate in setup() or act().")
    except Exception as e:
        return {"score": 0.0}, f"It crashed: {type(e).__name__}: {str(e)[:400]}"
    if r.get("policy_setup_s", 0) > setup_limit_s:
        return {"score": 0.0, "progress": 0.0}, (f"setup() took {r['policy_setup_s']} s (limit {setup_limit_s} s), so it counts "
                                                 "as 0. Do not learn, search or simulate in setup().")
    fb = f"On {n_seeds} design seeds it scored {r['score']:.2f}."
    if "progress" in r:
        fb += f" Progress (mean fraction of sub-goals done): {r['progress']:.2f}."
    return r, fb


def load_task(name):
    return importlib.import_module(f"speedruns.tasks.{name.replace('-', '_')}.task")


def write_task_env(task, folder):
    """Put task_env.py in a method's working folder: `from task_env import make_env` builds the task's
    environment (same as task.make_env()) from train.py or policy.py."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(folder, "task_env.py"), "w") as f:
        f.write(f"import sys\nsys.path.insert(0, {root!r})\n"
                f"from speedruns.common import load_task\nmake_env = load_task({task.NAME!r}).make_env\n")


def episode_success(task, env, obs):
    """A task decides success from the last observation (is_success(obs)) or, if the episode history
    matters, from its own env wrapper (episode_success(env, obs))."""
    if hasattr(task, "episode_success"):
        return bool(task.episode_success(env, obs))
    return bool(task.is_success(obs))


def load_policy(policy_dir):
    path = os.path.join(os.path.abspath(policy_dir), "policy.py")
    spec = importlib.util.spec_from_file_location(f"policy_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    # the folder stays on sys.path: policies may import their own files (task_env.py, weights) lazily in act()
    if os.path.dirname(path) not in sys.path:
        sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    return mod


_LOADED = {}


def evaluate(task, policy_dir, seeds, llm=None, clock="real", env_kw=None, reuse=False):
    """Run the policy on each seed. clock="real": while act() runs, the sim keeps stepping with the
    previous action (floor(latency / dt) steps). clock="paused": the sim waits for act().
    env_kw: passed to task.make_env (e.g. variant= for hidden surprises).
    reuse=True: use the policy already loaded and set up by an earlier evaluate of the same folder."""
    t_setup = time.perf_counter()
    key = os.path.abspath(policy_dir)
    if reuse and key in _LOADED:
        pol = _LOADED[key]
    else:
        pol = load_policy(policy_dir)
        if hasattr(pol, "setup"):  # always: a policy may calibrate in setup() without an LLM (llm is then None)
            pol.setup(llm)
        _LOADED[key] = pol
    t_setup = time.perf_counter() - t_setup
    env = task.make_env(**(env_kw or {}))
    dt = getattr(task, "DT", None) or env.unwrapped.dt
    act_dim = env.action_space.shape[0]
    lo, hi = env.action_space.low, env.action_space.high
    succ, prog, lat, lost = [], [], [], 0
    for s in seeds:
        obs, _ = env.reset(seed=s)
        a = np.zeros(act_dim)
        done = False
        if hasattr(pol, "reset"):  # reset() runs on the clock too: the sim steps with zero action meanwhile
            t0 = time.perf_counter()
            pol.reset()
            if clock == "real":
                for _ in range(int((time.perf_counter() - t0) // dt)):
                    obs, _, term, trunc, _ = env.step(a)
                    lost += 1
                    if term or trunc:
                        done = True
                        break
        while not done:
            t0 = time.perf_counter()
            new = pol.act(obs.copy())  # dict obs: shallow copy
            dl = time.perf_counter() - t0
            lat.append(dl)
            if clock == "real":
                for _ in range(int(dl // dt)):
                    obs, _, term, trunc, _ = env.step(a)
                    lost += 1
                    if term or trunc:
                        done = True
                        break
                if done:
                    break
            a = np.clip(np.asarray(new, dtype=float).reshape(act_dim), lo, hi)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
        succ.append(episode_success(task, env, obs))
        if hasattr(task, "episode_progress"):
            prog.append(float(task.episode_progress(env, obs)))
    env.close()
    extra = {"progress": round(float(np.mean(prog)), 4)} if prog else {}
    return {**extra, "score": float(np.mean(succ)), "successes": int(sum(succ)), "episodes": len(succ),
            "ms_per_action": round(1000 * float(np.median(lat)), 3),
            "steps_lost_to_latency": lost, "clock": clock, "policy_setup_s": round(t_setup, 1)}
