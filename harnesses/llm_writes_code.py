"""The LLM writes `def policy(obs): return (vx, vy)` once; the code then runs for free.

Protocol:
1. Ask for the policy code (task description + observation format).
2. Run it on one design episode (seed 1000, never used for evaluation).
3. If that episode fails or the code crashes, send one rewrite request with an
   episode summary. At most one rewrite.
4. Run the final code on every evaluation seed. No more LLM calls.

The code runs with `math` and `numpy` (as np) in a namespace with a small set of
builtins and no file, network or other imports. The LLM cost is counted once, on the
first evaluation row (`llm_cost_counted_here: true`); summaries divide it by episodes.
"""
import math
import os
import re
import signal

import numpy as np

from .base import Harness, make_row, run_episode

SYSTEM = ("You are a robotics engineer. You write short, correct Python control code. "
          "Reply with one ```python code block and nothing else.")
DESIGN_SEED = 1000
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "policies")

_SAFE_NAMES = ["abs", "min", "max", "range", "len", "float", "int", "sum", "enumerate", "zip",
               "round", "list", "tuple", "dict", "isinstance", "pow", "sorted", "any", "all",
               "bool", "str", "map", "filter", "reversed", "ValueError", "ZeroDivisionError",
               "Exception", "True", "False", "None", "print"]
_ALLOWED_IMPORTS = {"math": math, "numpy": np}


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in _ALLOWED_IMPORTS:
        return _ALLOWED_IMPORTS[name]
    raise ImportError(f"import of {name!r} is not allowed (only math and numpy)")


def _safe_builtins():
    import builtins
    b = {n: getattr(builtins, n) for n in _SAFE_NAMES if hasattr(builtins, n)}
    b["print"] = lambda *a, **k: None
    b["__import__"] = _guarded_import
    return b


def extract_code(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return (m.group(1) if m else (text or "")).strip()


def load_policy(code):
    """Exec the code in a fresh limited namespace and return its policy function."""
    ns = {"__builtins__": _safe_builtins(), "math": math, "np": np, "numpy": np}
    exec(compile(code, "<llm_policy>", "exec"), ns)
    if not callable(ns.get("policy")):
        raise ValueError("code does not define a function named policy")
    return ns["policy"]


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout("policy took longer than 5 s for one episode")


def run_code_episode(env, seed, code, limit_s=5.0):
    """Fresh exec per episode (no state leaks between episodes) with a time limit."""
    try:
        policy = load_policy(code)
    except Exception as e:
        return {"success": False, "score": 0.0, "steps": 0, "compute_s": 0.0,
                "error": f"load: {type(e).__name__}: {e}"[:300]}
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, limit_s)
    try:
        out = run_episode(env, seed, lambda obs: policy(dict(obs)))
    except _Timeout as e:
        out = {"success": False, "score": 0.0, "steps": 0, "compute_s": limit_s, "error": str(e)}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    return out


class LLMWritesCode(Harness):
    name = "llm_writes_code"
    needs_llm = True

    def __init__(self, allow_rewrite: bool = True):
        self.allow_rewrite = allow_rewrite
        self.final_code = None
        self.design_log = []

    def first_prompt(self, env, example_obs):
        return "\n".join([
            env.describe(), "",
            "Write a Python function `policy(obs)` that controls the robot for a whole episode. "
            "It is called once per step with the observation dict and must return a tuple (vx, vy).",
            f"Example observation dict: {example_obs!r}",
            "Rules: only `math` and `numpy` (available as np) can be used; no other imports, files "
            "or printing. Module-level variables may hold state; the code is re-executed at the "
            "start of every episode. It must run fast (well under 1 ms per call).",
            "Reply with only the code in one ```python block.",
        ])

    def rewrite_prompt(self, env, code, summary):
        return "\n".join([
            env.describe(), "",
            "You wrote this policy:", "```python", code, "```", "",
            f"Result of one test episode: {summary}", "",
            "Fix the policy so it succeeds. Same rules: define `policy(obs)` returning (vx, vy); "
            "only math and numpy (np); no other imports. Reply with only the code in one ```python block.",
        ])

    @staticmethod
    def summarize(env, out, code):
        """Episode summary sent as feedback: outcome plus the end state."""
        if out["error"]:
            return f"the code failed with {out['error']} after {out['steps']} steps."
        env2 = env.spawn()
        obs = env2.reset(DESIGN_SEED)
        try:
            pol = load_policy(code)
            states = [env2.obs_to_text(obs)]
            done = False
            while not done:
                obs, done, info = env2.step(pol(dict(obs)))
                if env2.t in (50, 100, 150):
                    states.append(env2.obs_to_text(obs))
            states.append(env2.obs_to_text(obs))
        except Exception:
            states = []
        s = (f"success={out['success']}, score={out['score']:.2f}, steps={out['steps']}. "
             "Observations at steps 0, 50, 100, 150 (when reached) and the final step: ")
        return s + " | ".join(states)

    def design(self, env, backend):
        stats = {"calls": 0, "tin": 0, "tout": 0, "usd": 0.0, "lat": 0.0}

        def ask(prompt):
            r = backend.complete(prompt, SYSTEM)
            stats["calls"] += 1
            stats["tin"] += r.tokens_in
            stats["tout"] += r.tokens_out
            stats["usd"] += r.usd
            stats["lat"] += r.latency_s
            return extract_code(r.text)

        example = env.reset(DESIGN_SEED)
        code = ask(self.first_prompt(env, example))
        out = run_code_episode(env, DESIGN_SEED, code)
        self.design_log = [{"attempt": 1, "design_success": out["success"],
                            "design_score": round(out["score"], 3), "error": out["error"]}]
        if self.allow_rewrite and not out["success"]:
            code = ask(self.rewrite_prompt(env, code, self.summarize(env, out, code)))
            out = run_code_episode(env, DESIGN_SEED, code)
            self.design_log.append({"attempt": 2, "design_success": out["success"],
                                    "design_score": round(out["score"], 3), "error": out["error"]})
        self.final_code = code
        return code, stats

    def save_code(self, env, model):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(model))
        tag = f"__{env.tag()}" if env.tag() else ""
        path = os.path.join(RESULTS_DIR, f"{safe}__{env.name}{tag}.py")
        with open(path, "w") as f:
            f.write(f"# Policy written by {model} for env '{env.name}' via harnesses/llm_writes_code.py\n")
            f.write(f"# Design attempts: {self.design_log}\n\n")
            f.write(self.final_code + "\n")
        return path

    def run(self, env, seeds, backend=None):
        code, st = self.design(env, backend)
        self.save_code(env, backend.model)
        rows = []
        for j, s in enumerate(seeds):
            out = run_code_episode(env, s, code)
            first = j == 0
            rows.append(make_row(
                model=backend.model, harness=self.name, env=env.name, seed=s, outcome=out,
                llm_calls=st["calls"] if first else 0,
                tokens_in=st["tin"] if first else 0, tokens_out=st["tout"] if first else 0,
                usd=st["usd"] if first else 0.0, llm_s=st["lat"] if first else 0.0,
                backend=backend.name, llm_cost_counted_here=first,
                design_attempts=len(self.design_log)))
        return rows
