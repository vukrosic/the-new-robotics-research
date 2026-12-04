"""Mix: program + run-time rewrite. Opus writes controller.py once (checked on 20 design seeds, up to 2
rewrites, like opus-program). The controller also defines a progress signal. At run time policy.py watches
that signal; when it stays above the controller's GOAL for PATIENCE_STEPS steps and stops improving, policy.py
sends Opus the task text, the running code and the recent (action, observation change) history, and loads
the rewritten controller. The sim keeps running with the last action while Opus answers (real-time clock).
Every episode starts again from the original controller. Task-general: uses only task.TEXT."""
import os
import re

from speedruns.common import design_check

META = {"tags": ["mix", "program"], "llms": ["opus"]}
SYSTEM = "You write robot controllers in Python. Reply with exactly one ```python code block containing the full file."

INTERFACE = """
Method for this run: you do not write policy.py yourself. Write `controller.py`; a fixed policy.py (already written)
calls it. controller.py must define:
  def act(obs) -> the action (same as the deliverable's act)
  optional def reset()  (start of each episode)
  def progress(obs) -> float   a scalar that is LOWER when the robot is doing well on the task right now
                               (it may keep its own state, for example integrate a velocity)
  GOAL = float                 progress at or below GOAL means "fine, nothing to fix"
  PATIENCE_STEPS = int         how many steps progress may stay above GOAL before it counts as stuck
At run time, if progress stays above GOAL for PATIENCE_STEPS steps and has not improved by 5% in the last
PATIENCE_STEPS // 2 steps, an LLM sees the recent actions and observations and rewrites controller.py while the
simulation keeps running with the last action (a rewrite takes about 20-60 s of simulated time).
So choose GOAL and PATIENCE_STEPS such that a working controller never triggers it, and a stuck or broken one does.
Write the best fixed controller you can: no learning, search or simulation, no LLM inside controller.py.
"""

POLICY = r'''"""opus-mix run-time harness: runs controller.py, asks the LLM to rewrite it when progress stalls."""
import collections
import json
import os
import re
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = __TASK__
SYSTEM = ("You fix a robot controller while the robot is running; every second you think, the robot keeps running "
          "with its last action. Reply with exactly one ```python code block containing the full controller.py.")
ORIGINAL = open(os.path.join(HERE, "controller.py")).read()
MAX_CALLS = 3       # rewrites per episode
HISTORY = 40        # steps of history shown to the LLM
_llm = None
S = {}


def setup(llm):
    global _llm
    _llm = llm


def _load(src):
    m = types.ModuleType("controller")
    m.__file__ = os.path.join(HERE, "controller.py")
    exec(compile(src, "controller.py", "exec"), m.__dict__)
    for name in ("act", "progress"):
        if not callable(getattr(m, name, None)):
            raise ValueError(f"controller.py has no {name}()")
    return m


def _code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def _use(src):
    m = _load(src)
    if hasattr(m, "reset"):
        m.reset()
    S.update(src=src, ctrl=m, run_start=None, best=None, last_improve=None)


def reset():
    S.clear()
    S.update(t=0, calls=0, hist=collections.deque(maxlen=HISTORY + 1))
    _use(ORIGINAL)


def _stuck(p):
    c = S["ctrl"]
    goal = float(getattr(c, "GOAL", 0.0))
    patience = int(np.clip(getattr(c, "PATIENCE_STEPS", 100), 10, 5000))
    t = S["t"]
    if p <= goal:
        S["run_start"] = None
        return False
    if S["run_start"] is None:
        S.update(run_start=t, best=p, last_improve=t)
    elif p < S["best"] - 0.05 * abs(S["best"]):
        S.update(best=p, last_improve=t)
    return t - S["run_start"] >= patience and t - S["last_improve"] >= patience // 2


def _history_text():
    h = list(S["hist"])
    rows = []
    for (o0, a0), (o1, _) in zip(h[:-1], h[1:]):
        rows.append("action " + " ".join(f"{x:+.3f}" for x in a0) + " | obs after " + " ".join(f"{x:+.4f}" for x in o1)
                    + " | change " + " ".join(f"{x:+.4f}" for x in (o1 - o0)))
    return "\n".join(rows)


def _note(d):
    with open(os.path.join(HERE, "rewrites.jsonl"), "a") as f:
        f.write(json.dumps(d) + "\n")


def _rewrite(p):
    S["calls"] += 1
    c = S["ctrl"]
    prompt = (TASK + "\nThis controller.py is running on the robot now (the policy.py harness calls act(obs), and "
              "progress(obs) where lower is better; GOAL and PATIENCE_STEPS decide when it counts as stuck):\n"
              "```python\n" + S["src"] + "```\n"
              f"It is stuck: at step {S['t']} of this episode progress is {p:.4f}, above GOAL={getattr(c, 'GOAL', None)} "
              f"for {S['t'] - S['run_start']} steps, best {S['best']:.4f}. This is rewrite {S['calls']} of at most {MAX_CALLS}.\n"
              f"Last {len(S['hist']) - 1} steps, oldest first (action sent, observation after it, change from the step before):\n"
              + _history_text() +
              "\nFind from the history why the robot does not respond as the controller expects, and write a new "
              "controller.py with the same interface (act, progress, GOAL, PATIENCE_STEPS, optional reset) that works "
              "from the robot's current state. reset() is not called after loading; module-level state starts fresh.")
    try:
        src = _code_of(_llm(prompt, SYSTEM))
        old = S["src"]
        _use(src)
        _note({"t": S["t"], "call": S["calls"], "progress": p, "ok": True})
        return old
    except Exception as e:
        _note({"t": S["t"], "call": S["calls"], "progress": p, "ok": False, "error": f"{type(e).__name__}: {e}"})
        S.update(run_start=None)
        return None


def _vec(obs):  # history shows the numeric part of the observation (dict observations: obs["observation"])
    return np.asarray(obs["observation"] if isinstance(obs, dict) else obs, dtype=float)


def act(obs):
    try:
        p = float(S["ctrl"].progress(obs))
    except Exception:
        p = float("nan")
    if np.isfinite(p) and _llm is not None and S["calls"] < MAX_CALLS and _stuck(p):
        _rewrite(p)
    try:
        a = np.asarray(S["ctrl"].act(obs), dtype=float)
    except Exception:
        if S["src"] == ORIGINAL:
            raise
        _use(ORIGINAL)  # a broken rewrite falls back to the original controller
        a = np.asarray(S["ctrl"].act(obs), dtype=float)
    S["hist"].append((_vec(obs), a))
    S["t"] += 1
    return a


reset()
'''


def code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def run(task, workdir, llm, attempts=3):
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(POLICY.replace("__TASK__", repr(task.TEXT)))
    prompt = task.TEXT + INTERFACE + "\nWrite controller.py."
    ctrl = os.path.join(workdir, "controller.py")
    best = None
    for i in range(attempts):
        with open(ctrl, "w") as f:
            f.write(code_of(llm(prompt, SYSTEM)))
        r, fb = design_check(task, workdir, 20)  # without the run-time LLM (llm=None: no rewrites)
        fb = "Without run-time rewrites: " + fb
        key = (r["score"], r.get("progress", 0))
        if best is None or key > best[0]:
            best = (key, open(ctrl).read())
        if r["score"] >= 1.0:
            break
        prompt = (task.TEXT + INTERFACE + "\nYour previous controller.py:\n```python\n" + open(ctrl).read()
                  + "```\n" + fb + "\nWrite an improved controller.py.")
    with open(ctrl, "w") as f:
        f.write(best[1])
