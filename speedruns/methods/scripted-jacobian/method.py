"""Reference: a hand-written controller, no LLM. Jacobian-transpose PD on the fingertip error.
Only knows the reach task."""
import os

META = {"tags": ["program", "human-written"], "llms": []}

POLICY = '''import numpy as np
L1, L2 = 0.1, 0.11
KP, KD = {kp}, {kd}

def act(obs):
    c1, c2, s1, s2 = obs[0], obs[1], obs[2], obs[3]
    q1, q2 = np.arctan2(s1, c1), np.arctan2(s2, c2)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    J = np.array([[-L1 * np.sin(q1) - L2 * s12, -L2 * s12],
                  [ L1 * np.cos(q1) + L2 * c12,  L2 * c12]])
    err = -np.asarray(obs[8:10])
    return np.clip(KP * J.T @ err - KD * np.asarray(obs[6:8]), -1, 1)
'''


def run(task, workdir, llm):
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(POLICY.format(kp=400.0, kd=0.3))
