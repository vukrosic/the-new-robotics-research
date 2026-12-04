"""Fixed controller for Gymnasium Reacher-v5.

Analytic inverse kinematics gives the target joint angles. A PD loop drives the
joints there. Arm geometry: base at origin, link 1 = 0.1 m, fingertip 0.11 m
past joint 2. Joint 2 limited to about +/-3.0 rad. Actuator gear = 200,
armature = 1, damping = 1, so q'' ~= 200*u - q'.
"""
import math

L1 = 0.1
L2 = 0.11
Q2_LIM = 2.95

# Critically damped PD: 200*kp = w^2, 200*kd + 1 = 2w, with w = 15 rad/s
_W = 15.0
KP = _W * _W / 200.0
KD = (2.0 * _W - 1.0) / 200.0


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def reset():
    pass


def _ik(tx, ty, q2_cur):
    d2 = tx * tx + ty * ty
    c2 = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    base = math.acos(c2)  # in [0, pi]
    base = min(base, Q2_LIM)
    best = None
    for s in (1.0, -1.0):
        q2 = s * base
        q1 = math.atan2(ty, tx) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
        cost = abs(q2 - q2_cur)
        if best is None or cost < best[0]:
            best = (cost, q1, q2)
    return best[1], best[2]


def act(obs):
    c1, c2 = float(obs[0]), float(obs[1])
    s1, s2 = float(obs[2]), float(obs[3])
    tx, ty = float(obs[4]), float(obs[5])
    v1, v2 = float(obs[6]), float(obs[7])

    q1 = math.atan2(s1, c1)
    q2 = math.atan2(s2, c2)

    q1_t, q2_t = _ik(tx, ty, q2)

    e1 = _wrap(q1_t - q1)
    e2 = q2_t - q2  # joint 2 is limited, no wrapping

    u1 = KP * e1 - KD * v1
    u2 = KP * e2 - KD * v2
    u1 = max(-1.0, min(1.0, u1))
    u2 = max(-1.0, min(1.0, u2))
    return [u1, u2]
