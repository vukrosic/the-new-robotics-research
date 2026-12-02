# Policy written by claude-haiku-5-5 for env 'moving_target' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math
import numpy as np

_vx_est = 0.0
_vy_est = 0.0
_init = False

MAX_SPEED = 0.02
LO, HI = 0.1, 0.9

def policy(obs):
    global _vx_est, _vy_est, _init

    rx = float(obs['robot_x'])
    ry = float(obs['robot_y'])
    tx = float(obs['target_x'])
    ty = float(obs['target_y'])
    tvx = float(obs['target_vx'])
    tvy = float(obs['target_vy'])
    delay = int(obs.get('obs_delay_steps', 0))

    # Smoothed target velocity estimate (target path turns smoothly).
    if not _init or int(obs.get('step', 0)) == 0:
        _vx_est = tvx
        _vy_est = tvy
        _init = True
    else:
        _vx_est = 0.5 * _vx_est + 0.5 * tvx
        _vy_est = 0.5 * _vy_est + 0.5 * tvy

    # Extrapolate target position over observation delay plus one step
    # of robot response, then keep the prediction inside the target box.
    lead = delay + 1
    px = min(max(tx + _vx_est * lead, LO), HI)
    py = min(max(ty + _vy_est * lead, LO), HI)

    dx = px - rx
    dy = py - ry
    dist = math.sqrt(dx * dx + dy * dy)

    if dist > MAX_SPEED:
        scale = MAX_SPEED / dist
        return (dx * scale, dy * scale)
    return (dx, dy)
