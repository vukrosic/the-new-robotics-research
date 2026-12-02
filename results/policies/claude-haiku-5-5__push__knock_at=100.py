# Policy written by claude-haiku-5-5 for env 'push' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math
import numpy as np

R_ROBOT = 0.025
R_BLOCK = 0.05
CONTACT = R_ROBOT + R_BLOCK      # 0.075 centre-to-centre at contact
VMAX = 0.02
GOAL_TOL = 0.03                  # stop pushing inside this radius (success needs 0.05)
STAGE_DIST = 0.10                # staging point distance behind block
SIDE_CLEAR = 0.09                # keep robot out of this radius around block when routing
WAYPOINT_OFF = 0.15              # lateral detour distance around block


def _clip_table(p):
    m = R_ROBOT
    return (min(max(p[0], m), 1 - m), min(max(p[1], m), 1 - m))


def _seg_dist(p, a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    qx, qy = ax + t * dx, a[1] + t * dy
    return math.hypot(p[0] - qx, p[1] - qy)


def _step_to(cur, tgt):
    dx, dy = tgt[0] - cur[0], tgt[1] - cur[1]
    d = math.hypot(dx, dy)
    if d <= VMAX:
        return (dx, dy)
    return (dx * VMAX / d, dy * VMAX / d)


def policy(obs):
    rx, ry = obs['robot_x'], obs['robot_y']
    bx, by = obs['block_x'], obs['block_y']
    gx, gy = obs['goal_x'], obs['goal_y']

    dgx, dgy = gx - bx, gy - by
    dbg = math.hypot(dgx, dgy)
    if dbg < GOAL_TOL:
        return (0.0, 0.0)

    ux, uy = dgx / dbg, dgy / dbg      # push direction (block -> goal)
    px, py = -uy, ux                   # perpendicular

    relx, rely = rx - bx, ry - by
    along = relx * ux + rely * uy      # negative = robot behind block
    perp = relx * px + rely * py
    dist_rb = math.hypot(relx, rely)

    # Aligned behind the block: push toward goal.
    if -0.12 < along < -0.06 and abs(perp) < 0.01:
        return (VMAX * ux, VMAX * uy)

    # Too close to block but not aligned: back off radially first.
    if dist_rb < SIDE_CLEAR:
        if dist_rb < 1e-9:
            return (VMAX, 0.0)
        return (VMAX * relx / dist_rb, VMAX * rely / dist_rb)

    # Staging point: behind the block on the side away from the goal.
    stage = _clip_table((bx - ux * STAGE_DIST, by - uy * STAGE_DIST))

    # Route around the block if the straight path would clip it.
    target = stage
    if _seg_dist((bx, by), (rx, ry), stage) < SIDE_CLEAR:
        s = 1.0 if perp >= 0 else -1.0
        w = _clip_table((bx + s * WAYPOINT_OFF * px - ux * 0.05,
                         by + s * WAYPOINT_OFF * py - uy * 0.05))
        target = w

    return _step_to((rx, ry), target)
