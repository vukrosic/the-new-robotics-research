import numpy as np

L1, L2 = 0.1, 0.11
KP, KD = 6.0, 0.6
KC = 30.0  # cartesian correction gain near target


def reset():
    pass


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _ik(x, y, q2_now):
    r2 = x * x + y * y
    c2 = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c2 = np.clip(c2, -1.0, 1.0)
    q2 = np.arccos(c2)
    q2 = min(q2, 2.9)
    if q2_now < 0:
        q2 = -q2
    q1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return q1, q2


def act(obs):
    obs = np.asarray(obs, dtype=float)
    q1 = np.arctan2(obs[2], obs[0])
    q2 = np.arctan2(obs[3], obs[1])
    qd = obs[6:8]
    tx, ty = obs[4], obs[5]
    err = obs[8:10]  # fingertip - target

    t1, t2 = _ik(tx, ty, q2)
    e = np.array([_wrap(t1 - q1), t2 - q2])
    u = KP * e - KD * qd

    # Jacobian-transpose fine correction when close
    if np.linalg.norm(err) < 0.03:
        s1, c1 = np.sin(q1), np.cos(q1)
        s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
        J = np.array([[-L1 * s1 - L2 * s12, -L2 * s12],
                      [L1 * c1 + L2 * c12, L2 * c12]])
        u += -KC * J.T @ err * 10.0

    return np.clip(u, -1.0, 1.0).tolist()
