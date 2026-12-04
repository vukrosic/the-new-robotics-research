"""Reference: hand-written, no LLM, written knowing the reach-fault fault. Jacobian-transpose PD
(as scripted-jacobian) plus an online estimate of each joint's torque sign: a running regression of the
joint's velocity change on its own torque. A negative estimate flips that joint's command.
Shows that reach-fault is solvable by a controller that adapts. Only knows the reach tasks."""
import os

META = {"tags": ["program", "human-written"], "llms": []}

POLICY = '''import numpy as np
L1, L2 = 0.1, 0.11
KP, KD = 400.0, 0.3
FORGET = 0.98
_s = {}

def reset():
    _s.clear()
    _s.update(sxy=np.zeros(2), sxx=np.full(2, 1e-6), prev=None, sign=np.ones(2))

reset()

def act(obs):
    obs = np.asarray(obs, dtype=float)
    qd = obs[6:8]
    if _s["prev"] is not None:
        a0, qd0 = _s["prev"]
        dq = qd - qd0
        _s["sxy"] = FORGET * _s["sxy"] + a0 * dq
        _s["sxx"] = FORGET * _s["sxx"] + a0 * a0
        b = _s["sxy"] / _s["sxx"]
        strong = _s["sxx"] > 0.5
        _s["sign"] = np.where(strong & (b < 0), -1.0, np.where(strong & (b > 0), 1.0, _s["sign"]))
    c1, c2, s1, s2 = obs[0], obs[1], obs[2], obs[3]
    q1, q2 = np.arctan2(s1, c1), np.arctan2(s2, c2)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    J = np.array([[-L1 * np.sin(q1) - L2 * s12, -L2 * s12],
                  [ L1 * np.cos(q1) + L2 * c12,  L2 * c12]])
    u = np.clip(KP * J.T @ (-obs[8:10]) - KD * qd, -1, 1)
    sent = u * _s["sign"]
    _s["prev"] = (sent, qd.copy())  # regress on the torque sent, so b estimates the joint's own gain
    return sent
'''


def run(task, workdir, llm):
    with open(os.path.join(workdir, "policy.py"), "w") as f:
        f.write(POLICY)
