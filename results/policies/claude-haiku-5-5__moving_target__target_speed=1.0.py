# Policy written by claude-haiku-5-5 for env 'moving_target' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math

_state = {"vx": 0.0, "vy": 0.0, "last_step": -1}
V_MAX = 0.02
LO, HI = 0.1, 0.9
ALPHA = 0.3  # EMA weight for target velocity estimate


def _reflect(p):
    # Fold a position back into [LO, HI] to match the box bounce.
    span = HI - LO
    q = (p - LO) % (2.0 * span)
    if q > span:
        q = 2.0 * span - q
    return LO + q


def policy(obs):
    s = int(obs["step"])
    if s <= 0 or s < _state["last_step"]:
        _state["vx"] = 0.0
        _state["vy"] = 0.0
    _state["last_step"] = s

    _state["vx"] = (1.0 - ALPHA) * _state["vx"] + ALPHA * float(obs["target_vx"])
    _state["vy"] = (1.0 - ALPHA) * _state["vy"] + ALPHA * float(obs["target_vy"])

    rx, ry = float(obs["robot_x"]), float(obs["robot_y"])
    tx, ty = float(obs["target_x"]), float(obs["target_y"])
    vx, vy = _state["vx"], _state["vy"]
    d = float(obs["obs_delay_steps"])

    # Intercept point: predict target at time d + t, where t is the robot's flight time.
    t = 0.0
    ax, ay = tx, ty
    for _ in range(5):
        ax = _reflect(tx + vx * (d + t))
        ay = _reflect(ty + vy * (d + t))
        t = math.hypot(ax - rx, ay - ry) / V_MAX

    dx, dy = ax - rx, ay - ry
    n = math.hypot(dx, dy)
    if n > V_MAX:
        dx *= V_MAX / n
        dy *= V_MAX / n
    return (float(dx), float(dy))
