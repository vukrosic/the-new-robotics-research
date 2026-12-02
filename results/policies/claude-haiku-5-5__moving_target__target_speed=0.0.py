# Policy written by claude-haiku-5-5 for env 'moving_target' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math

def policy(obs):
    d = int(obs.get('obs_delay_steps', 0))
    # Compensate for observation delay by extrapolating the target's last per-step motion.
    tx = obs['target_x'] + obs.get('target_vx', 0.0) * d
    ty = obs['target_y'] + obs.get('target_vy', 0.0) * d
    dx = tx - obs['robot_x']
    dy = ty - obs['robot_y']
    dist = math.hypot(dx, dy)
    if dist < 1e-12:
        return (0.0, 0.0)
    vmax = 0.02
    gain = 0.5  # proportional gain: speed = 0.5 * distance, capped at vmax
    speed = min(vmax, gain * dist)
    return (dx / dist * speed, dy / dist * speed)
