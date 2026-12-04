import numpy as np

DT = 0.04
DECEL = 0.6        # assumed puck sliding deceleration, m/s^2
BACK = 0.07        # stand-off behind puck before pushing
_s = {}


def reset():
    _s.clear()
    _s.update(phase=0, t=0, dir=None, z0=None)


reset()


def _act_to(target, grip, gain=10.0):
    a = gain * (np.asarray(target) - grip)
    return np.clip(a, -1, 1)


def act(obs):
    o = obs["observation"]
    grip = o[0:3]
    puck = o[3:6]
    goal = obs["desired_goal"]
    pv = (o[14:17] + o[20:23]) / DT     # absolute puck velocity m/s
    gv = o[20:23] / DT
    _s["t"] += 1
    if _s["z0"] is None:
        _s["z0"] = puck[2]
    d = goal[:2] - puck[:2]
    dist = np.linalg.norm(d)
    u = d / (dist + 1e-9)
    if _s["phase"] < 2:
        _s["dir"] = u
    u = _s["dir"] if _s["phase"] >= 2 else u
    behind = puck[:2] - u * BACK
    out = np.zeros(4)

    if _s["phase"] == 0:  # move above the behind point
        tgt = np.array([behind[0], behind[1], _s["z0"] + 0.06])
        out[:3] = _act_to(tgt, grip)
        if np.linalg.norm(grip[:2] - behind) < 0.015:
            _s["phase"] = 1
    elif _s["phase"] == 1:  # descend
        tgt = np.array([behind[0], behind[1], _s["z0"]])
        out[:3] = _act_to(tgt, grip)
        if abs(grip[2] - _s["z0"]) < 0.01 and np.linalg.norm(grip[:2] - behind) < 0.02:
            _s["phase"] = 2
    elif _s["phase"] == 2:  # push with rising speed until puck has enough
        # remaining distance after puck leaves (gripper cannot add more)
        u_now = d / (dist + 1e-9)
        v_des = np.sqrt(2 * DECEL * max(dist, 0.0))
        v_puck = float(pv[:2] @ u_now)
        if v_puck >= v_des * 0.97 or dist < 0.02:
            _s["phase"] = 3
        else:
            v_g = float(gv[:2] @ u_now)
            v_cmd = min(v_g + 0.35, v_des)
            # lateral correction: keep gripper on puck->goal line
            rel = grip[:2] - puck[:2]
            lat = rel - (rel @ u_now) * u_now
            vel = u_now * v_cmd - 8.0 * lat
            out[:2] = np.clip(vel * DT / 0.05, -1, 1)
            out[2] = np.clip(10 * (_s["z0"] - grip[2]), -1, 1)
    else:  # retreat to avoid second contact
        tgt = grip.copy()
        tgt[:2] = grip[:2] - u * 0.05
        tgt[2] = _s["z0"] + 0.08
        out[:3] = _act_to(tgt, grip, 5.0)
    return [float(x) for x in out]
