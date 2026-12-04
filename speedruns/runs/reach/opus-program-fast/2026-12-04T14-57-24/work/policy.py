import numpy as np

L1, L2 = 0.1, 0.11
KP, KD = 2.0, 0.2
Q2_LIM = 3.0


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _fk(q1, q2):
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)
    return np.array([x, y])


def _ik(t, q):
    d2 = float(t @ t)
    c2 = (d2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c2 = np.clip(c2, -1.0, 1.0)
    base = np.arccos(c2)
    best, best_cost = None, None
    for s in (1.0, -1.0):
        q2 = s * base
        if abs(q2) > Q2_LIM:
            q2 = np.sign(q2) * Q2_LIM
        q1 = np.arctan2(t[1], t[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
        cost = abs(_wrap(q1 - q[0])) + abs(q2 - q[1])
        if best_cost is None or cost < best_cost:
            best, best_cost = np.array([q1, q2]), cost
    return best


def reset():
    pass


def act(obs):
    obs = np.asarray(obs, dtype=float)
    q1 = np.arctan2(obs[2], obs[0])
    q2 = np.arctan2(obs[3], obs[1])
    qd = obs[6:8]
    tip = _fk(q1, q2)
    target = tip - obs[8:10]
    qt = _ik(target, np.array([q1, q2]))
    e = np.array([_wrap(qt[0] - q1), qt[1] - q2])
    u = KP * e - KD * qd
    return [float(np.clip(u[0], -1, 1)), float(np.clip(u[1], -1, 1))]
