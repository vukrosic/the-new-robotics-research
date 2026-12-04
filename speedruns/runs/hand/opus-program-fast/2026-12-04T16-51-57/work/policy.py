import numpy as np

_t = [0]
_lo = None
_hi = None


def setup(llm=None):
    pass


def reset():
    _t[0] = 0


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _yaw_err(qc, qt):
    qc = np.asarray(qc, float)
    qt = np.asarray(qt, float)
    conj = qc * np.array([1, -1, -1, -1])
    e = _qmul(qt, conj)
    if e[0] < 0:
        e = -e
    return 2.0 * np.arctan2(e[3], e[0])


def _norm(rad_targets):
    from task_env import make_env  # noqa: F401  (not used at runtime)


# neutral pose in normalized units [-1,1]
BASE = np.array([
    0.0, 0.0,          # wrist
    0.0, -0.2, -0.2,   # FF: abd, MCP, PIP
    0.0, -0.2, -0.2,   # MF
    0.0, -0.2, -0.2,   # RF
    -1.0, 0.0, -0.2, -0.2,  # LF: metacarpal, abd, MCP, PIP
    0.3, 0.6, 0.0, 0.0, -0.3,  # thumb
])

ABD = [2, 5, 8, 12]
MCP = [3, 6, 9, 13]
PIP = [4, 7, 10, 14]


def act(obs):
    _t[0] += 1
    t = _t[0]
    o = obs["observation"]
    qc = obs["achieved_goal"][3:7]
    qt = obs["desired_goal"][3:7]
    err = _yaw_err(qc, qt)
    a = BASE.copy()

    # cube angular velocity about z for damping
    wz = o[53]
    mag = abs(err)
    if mag < 0.06 and abs(wz) < 0.3:
        return np.clip(a, -1, 1).tolist()

    direction = np.sign(err)
    amp = float(np.clip(mag / 0.6, 0.25, 1.0))
    # slow down near goal / when spinning fast in right direction
    if direction * wz > 1.5:
        amp *= 0.3

    period = 10.0
    ph = 2 * np.pi * (t % period) / period
    s = np.sin(ph)
    c = np.cos(ph)

    # finger gait: abduct sweeps sideways while fingers flexed (in contact),
    # return stroke with fingers extended (lifted off cube)
    contact = 1.0 if c > 0 else 0.0
    for k, i in enumerate(ABD):
        side = 1.0 if k < 2 else 1.0
        a[i] = BASE[i] + direction * amp * 0.8 * s * side
    for i in MCP:
        a[i] = BASE[i] + 0.5 * contact * amp
    for i in PIP:
        a[i] = BASE[i] + 0.3 * contact * amp

    # thumb opposes: push cube edge in the opposite tangential direction
    a[15] = BASE[15] - direction * amp * 0.6 * s
    a[17] = BASE[17] + 0.3 * contact * amp
    a[18] = BASE[18] + 0.3 * contact * amp

    # wrist small tilt to keep cube centered on palm
    pos = o[54:57]
    a[0] = np.clip(-4.0 * (pos[1] - 0.87), -0.5, 0.5) if False else 0.0
    a[1] = direction * 0.15 * amp * s

    return np.clip(a, -1, 1).tolist()
