# Policy written by claude-haiku-5-5 for env 'push' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': False, 'design_score': 0.0, 'error': None}, {'attempt': 2, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math

_R = 0.025
_RB = 0.05
_VMAX = 0.02
_TOL = 0.035
_MARGIN = 0.035
_PUSH_D = _R + _RB        # centre-to-centre contact distance, 0.075
_CLEAR = _PUSH_D + 0.04   # robot path keeps this distance from other block centres
_LAT_TOL = 0.012
_active = None


def _clamp(p):
    return (min(max(p[0], _MARGIN), 1.0 - _MARGIN),
            min(max(p[1], _MARGIN), 1.0 - _MARGIN))


def _seg_closest(p, a, b):
    ax, ay = a
    abx, aby = b[0] - ax, b[1] - ay
    l2 = abx * abx + aby * aby
    if l2 < 1e-12:
        return a
    t = ((p[0] - ax) * abx + (p[1] - ay) * aby) / l2
    t = max(0.0, min(1.0, t))
    return (ax + t * abx, ay + t * aby)


def _step_to(rx, ry, tx, ty):
    dx, dy = tx - rx, ty - ry
    d = math.hypot(dx, dy)
    if d <= _VMAX:
        return dx, dy
    return dx / d * _VMAX, dy / d * _VMAX


def _route(robot, target, blocks, skip):
    # One-step detour: if a non-active block sits near the straight path,
    # aim at a point on its far side at distance _CLEAR.
    for j in range(4):
        if j == skip:
            continue
        ox, oy = blocks[j]
        q = _seg_closest((ox, oy), robot, target)
        dx, dy = q[0] - ox, q[1] - oy
        dq = math.hypot(dx, dy)
        if dq < _CLEAR:
            if dq > 1e-9:
                nx, ny = dx / dq, dy / dq
            else:
                sx, sy = target[0] - robot[0], target[1] - robot[1]
                sl = math.hypot(sx, sy) or 1.0
                nx, ny = -sy / sl, sx / sl
            return _clamp((ox + nx * _CLEAR, oy + ny * _CLEAR))
    return target


def policy(obs):
    global _active
    if obs['step'] == 0:
        _active = None

    robot = (obs['robot_x'], obs['robot_y'])
    blocks = [(obs['block%d_x' % i], obs['block%d_y' % i]) for i in range(1, 5)]
    goals = [(obs['goal%d_x' % i], obs['goal%d_y' % i]) for i in range(1, 5)]
    dists = [math.hypot(blocks[i][0] - goals[i][0], blocks[i][1] - goals[i][1])
             for i in range(4)]

    if _active is None or dists[_active] < _TOL:
        todo = [i for i in range(4) if dists[i] >= _TOL]
        if not todo:
            _active = None
            return (0.0, 0.0)
        _active = min(todo, key=lambda i: dists[i])

    k = _active
    bx, by = blocks[k]
    gx, gy = goals[k]
    gd = dists[k]
    ux, uy = (gx - bx) / gd, (gy - by) / gd
    nx, ny = -uy, ux
    rx, ry = robot[0] - bx, robot[1] - by
    along = rx * ux + ry * uy   # negative: robot is on the back side of the block
    perp = rx * nx + ry * ny

    # Push: robot directly behind the block, in contact range.
    if -0.13 < along < -0.07 and abs(perp) < _LAT_TOL:
        return ux * _VMAX, uy * _VMAX

    side = 1.0 if perp >= 0 else -1.0
    if along <= -0.07:
        # Behind the block: line up on the push point.
        target = (bx - ux * 0.10, by - uy * 0.10)
    elif abs(perp) < 0.12:
        # Level with or in front of the block: swing out to its side.
        target = (bx + nx * side * 0.15, by + ny * side * 0.15)
    else:
        # Beside the block, ahead of its back: move to the rear flank.
        target = (bx - ux * 0.16 + nx * side * 0.14,
                  by - uy * 0.16 + ny * side * 0.14)

    target = _clamp(target)
    target = _route(robot, target, blocks, k)
    return _step_to(robot[0], robot[1], target[0], target[1])
