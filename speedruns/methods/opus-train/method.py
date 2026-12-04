"""Train: Opus writes train.py, which trains a neural network policy on the CPU and writes policy.py
(plus weight files). The method runs it, checks 20 design seeds, and asks for a fix up to 2 times."""
import os
import re
import shutil
import subprocess
import sys

from speedruns.common import evaluate

META = {"tags": ["train"], "llms": ["opus"]}
SYSTEM = "You write robot learning code in Python. Reply with exactly one ```python code block containing the full file."
LIMITS = ("Write train.py. Running `python train.py` in the working folder must train a neural-network policy "
          "(no hand-written controller as the final policy) and write policy.py plus any weight files it loads. "
          "Limits: laptop CPU (Apple M4), under 2 GB of memory, training must finish within {cap} s; it is killed at {kill} s. "
          "Print progress lines.")


def code_of(text):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def run(task, workdir, llm, attempts=3, cap=300):
    limits = LIMITS.format(cap=cap, kill=cap + 30)
    prompt = task.TEXT + "\n" + limits
    best, snap = None, workdir.rstrip("/") + "_best"
    for i in range(attempts):
        src = code_of(llm(prompt, SYSTEM))
        with open(os.path.join(workdir, "train.py"), "w") as f:
            f.write(src)
        try:
            p = subprocess.run(["nice", "-n", "10", sys.executable, "train.py"], cwd=workdir,
                               capture_output=True, text=True, timeout=cap + 30)
            log = (p.stdout[-1500:] + "\n" + p.stderr[-1500:]).strip()
            if p.returncode != 0:
                raise RuntimeError(f"train.py exited {p.returncode}")
            r = evaluate(task, workdir, task.DESIGN_SEEDS[:20])
            fb = f"Training log tail:\n{log}\nOn 20 design seeds the policy scored {r["score"]:.2f}" + (f", progress {r['progress']:.2f}." if "progress" in r else ".")
        except subprocess.TimeoutExpired:
            r, fb = {"score": 0.0}, f"train.py was killed at {cap + 30} s."
        except Exception as e:
            r, fb = {"score": 0.0}, f"Failed: {type(e).__name__}: {e}\n{locals().get('log', '')}"
        key = (r["score"], r.get("progress", 0))
        if best is None or key > best:  # keep the best attempt's files
            best = key
            shutil.rmtree(snap, ignore_errors=True)
            shutil.copytree(workdir, snap)
        if r["score"] >= 1.0:
            break
        prompt = (task.TEXT + "\n" + limits + "\nYour previous train.py:\n```python\n" + src + "```\n"
                  + fb + "\nWrite an improved train.py.")
    if best is not None and os.path.isdir(snap):
        shutil.rmtree(workdir)
        shutil.move(snap, workdir)
