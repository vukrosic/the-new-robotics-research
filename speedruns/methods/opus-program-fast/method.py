"""Program, fast: Opus at low effort writes a short policy.py (at most 150 lines, no search or training in setup).
It rewrites from a 10-seed check while the 60 s budget lasts."""
import os
import re
import time

from speedruns.common import design_check

META = {"tags": ["program"], "llms": ["opus"]}
BUDGET_S = 60
SYSTEM = ("You write robot controllers in Python. Reply with exactly one ```python code block containing the full "
          "file, at most 150 lines, no explanation.")
RULES = ("\nWrite policy.py: a fixed controller. At most 150 lines. No learning, no search or simulation in setup(), "
         "no LLM at run time.")


def code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def run(task, workdir, llm):
    t0 = time.perf_counter()
    prompt = task.TEXT + RULES
    best = None
    while True:
        code = code_of(llm(prompt, SYSTEM, effort="low"))
        with open(os.path.join(workdir, "policy.py"), "w") as f:
            f.write(code)
        r, fb = design_check(task, workdir, 10, limit_s=20, clock="paused")
        key = (r["score"], r.get("progress", 0))
        if best is None or key > best[0]:
            best = (key, code)
        elapsed = time.perf_counter() - t0
        if key[0] >= 1.0 or elapsed > BUDGET_S * 0.6:  # no time for another call
            break
        prompt = (task.TEXT + RULES + "\nYour previous policy.py:\n```python\n" + code + "```\n" + fb
                  + "\nWrite an improved policy.py.")
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(best[1])
