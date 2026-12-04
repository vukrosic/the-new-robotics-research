"""Program: Opus writes policy.py once, checks it on 20 design seeds, rewrites up to 2 times.
A policy whose setup() takes over 5 s, or whose 20-seed check takes over 60 s, counts as 0 (no learning or search)."""
import os
import re

from speedruns.common import design_check

META = {"tags": ["program"], "llms": ["opus"]}
SYSTEM = "You write robot controllers in Python. Reply with exactly one ```python code block containing the full file."
RULES = ("\nWrite policy.py: a fixed controller. No learning, no search or simulation in setup() or act(), no LLM "
         "at run time. setup() must finish within 5 s.")


def code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def run(task, workdir, llm, attempts=3):
    prompt = task.TEXT + RULES
    best = None
    for i in range(attempts):
        code = code_of(llm(prompt, SYSTEM))
        with open(os.path.join(workdir, "policy.py"), "w") as f:
            f.write(code)
        r, fb = design_check(task, workdir, 20)
        key = (r["score"], r.get("progress", 0))
        if best is None or key > best[0]:
            best = (key, code)
        if r["score"] >= 1.0:
            break
        prompt = task.TEXT + RULES + "\nYour previous policy.py:\n```python\n" + code + "```\n" + fb + "\nWrite an improved policy.py."
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(best[1])
