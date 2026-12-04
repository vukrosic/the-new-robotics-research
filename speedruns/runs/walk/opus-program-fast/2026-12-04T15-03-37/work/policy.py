import numpy as np

L1, L2 = 0.45, 0.5
VD = 0.6
TS = 0.25
KV = 0.12
state = {"stance": True, "t": 0}


def reset():
    state["stance"] = True
    state["t"] = 0


def clip(x):
    return float(np.clip(x, -1.0, 1.0))


def foot_height(obs):
    z, th = obs[0], obs[1]
    q1, q2 = obs[2], obs[3]
    a1 = th + q1
    a2 = a1 + q2
    hip_z = z - 0.2 * np.cos(th)
    return hip_z - L1 * np.cos(a1) - L2 * np.cos(a2)


def act(obs):
    obs = np.asarray(obs, dtype=float)
    z, th = obs[0], obs[1]
    q1, q2, q3 = obs[2], obs[3], obs[4]
    vx, vz, w = obs[5], obs[6], obs[7]
    dq1, dq2, dq3 = obs[8], obs[9], obs[10]
    state["t"] += 1

    fz = foot_height(obs)
    stance = fz < 0.13
    state["stance"] = stance

    # torso target: slight lean forward proportional to speed error
    th_t = float(np.clip(0.03 + 0.05 * (VD - vx), -0.08, 0.1))

    if stance:
        # hip: stabilize torso attitude
        e = th - th_t
        u1 = 3.0 * e + 0.3 * w
        # knee: thrust when rebounding, hold when compressing
        if vz > 0.0:
            u2 = 2.5 * (0.0 - q2) - 0.05 * dq2 + 0.5
        else:
            u2 = 2.0 * (-0.15 - q2) - 0.1 * dq2
        # foot: keep flat-ish, push toe slightly
        a2 = th + q1 + q2
        u3 = 1.5 * (-a2 - q3) - 0.05 * dq3
    else:
        # flight: foot placement (Raibert)
        d = vx * TS / 2.0 + KV * (vx - VD)
        d = float(np.clip(d, -0.3, 0.3))
        psi = -np.arcsin(d / 0.9)
        kn = -0.35
        a1_t = psi - 0.5 * kn
        q1_t = a1_t - th
        u1 = 3.0 * (q1_t - q1) - 0.1 * dq1
        u2 = 2.5 * (kn - q2) - 0.08 * dq2
        a2 = th + q1 + q2
        u3 = 1.5 * (-a2 - q3) - 0.05 * dq3

    # safety: if torso tilting fast, prioritize attitude
    if abs(th) > 0.15:
        u1 += 2.0 * np.sign(th)

    return [clip(u1), clip(u2), clip(u3)]
