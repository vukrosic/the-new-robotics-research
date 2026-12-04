"""Drive: no setup. At run time every act() asks Opus for the next action (one torque per joint) from the
observation."""
import os

META = {"tags": ["drive"], "llms": ["opus"]}

POLICY = '''import re
TASK = {task_text!r}
N = {n}
_llm = None
SYSTEM = "You control a robot in real time. Reply with only {n} numbers: {names}, each in [-1, 1]."

def setup(llm):
    global _llm
    _llm = llm

def act(obs):
    o = (repr({{k: ([round(float(x), 4) for x in v] if hasattr(v, "shape") else v) for k, v in obs.items()}})
         if isinstance(obs, dict) else ", ".join(f"{{x:.4f}}" for x in obs))
    txt = _llm(TASK + "\\nCurrent observation: " + o
               + "\\nNext action ({names}):", SYSTEM)
    nums = re.findall(r"-?\\d+(?:\\.\\d+)?", txt)
    return [float(x) for x in nums[:N]] if len(nums) >= N else [0.0] * N
'''


def run(task, workdir, llm):
    env = task.make_env()
    n = env.action_space.shape[0]
    env.close()
    names = " ".join(f"torque{i + 1}" for i in range(n))
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(POLICY.format(task_text=task.TEXT, n=n, names=names))
