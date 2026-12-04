"""Reference floor: the robot does nothing (all-zero action every step). No LLM. Works on every task;
a method that cannot beat it has learned nothing."""
import os

META = {"tags": ["baseline", "human-written"], "llms": []}


def run(task, workdir, llm):
    env = task.make_env()
    n = env.action_space.shape[0]
    env.close()
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(f"def act(obs):\n    return [0.0] * {n}\n")
