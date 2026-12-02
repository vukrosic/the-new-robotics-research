# Policy written by claude-haiku-5-5 for env 'moving_target' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math

_vx = 0.0
_vy = 0.0
_LO = 0.1
_HI = 0.9
_MAX = 0.02
_ALPHA = 0.3


def _fold(p):
    # Reflect a position into [_LO, _HI] to match the target's bouncing box.
    span = _HI - _LO
    q = (p - _LO) % (2.0 * span)
    if q > span:
        q = 2.0 * span - q
    return _LO + q


def policy(obs):
    global _vx, _vy
    rx = float(obs['robot_x'])
    ry = float(obs['robot_y'])
    tx = float(obs['target_x'])
    ty = float(obs['target_y'])
    tvx = float(obs['target_vx'])
    tvy = float(obs['target_vy'])
    d = int(obs.get('obs_delay_steps', 0))

    if int(obs.get('step', 0)) == 0:
        _vx = tvx
        _vy = tvy
    else:
        # Smooth the target velocity estimate to reduce noise from random turns.
        _vx = (1.0 - _ALPHA) * _vx + _ALPHA * tvx
        _vy = (1.0 - _ALPHA) * _vy + _ALPHA * tvy

    # Lead the target by the observation delay plus one step of robot latency.
    lead = d + 1
    px = _fold(tx + _vx * lead)
    py = _fold(ty + _vy * lead)

    dx = px - rx
    dy = py - ry
    n = math.hypot(dx, dy)
    if n > _MAX:
        s = _MAX / n
        dx *= s
        dy *= s
    return (dx, dy)
