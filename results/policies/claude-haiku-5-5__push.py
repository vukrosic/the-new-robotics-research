# Policy written by claude-haiku-5-5 for env 'push' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math

_R_ROBOT = 0.025
_R_BLOCK = 0.05
_CONTACT = _R_ROBOT + _R_BLOCK      # 0.075: centre distance at contact
_V = 0.02                           # max robot step
_LO = _R_ROBOT
_HI = 1.0 - _R_ROBOT
_PRE = _CONTACT + 0.01              # behind-block standoff used for pushing
_PUSH_R = 0.12                      # aligned-push region radius
_ZONE = 0.11                        # near-block radius: escape radially if misaligned
_ESC = 0.135                        # escape ring radius
_BLOCK_CLEAR = 0.08                 # min allowed centre distance on a routing path
_WP_LAT = 0.15
_WP_BACK = 0.10


def _clip(x, y):
    return min(max(x, _LO), _HI), min(max(y, _LO), _HI)


def _toward(tx, ty, rx, ry):
    vx, vy = tx - rx, ty - ry
    d = math.hypot(vx, vy)
    if d > _V:
        s = _V / d
        vx, vy = vx * s, vy * s
    return vx, vy


def _seg_dist(p, a, b):
    abx, aby = b[0] - a[0], b[1] - a[1]
    l2 = abx * abx + aby * aby
    t = 0.0
    if l2 > 1e-12:
        t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / l2
        t = min(max(t, 0.0), 1.0)
    qx, qy = a[0] + t * abx, a[1] + t * aby
    return math.hypot(p[0] - qx, p[1] - qy)


def policy(obs):
    rx, ry = obs['robot_x'], obs['robot_y']
    bx, by = obs['block_x'], obs['block_y']
    gx, gy = obs['goal_x'], obs['goal_y']

    gdx, gdy = gx - bx, gy - by
    gd = math.hypot(gdx, gdy)
    if gd < 1e-9:
        return (0.0, 0.0)
    dx, dy = gdx / gd, gdy / gd     # unit push direction

    relx, rely = rx - bx, ry - by
    rd = math.hypot(relx, rely)
    along = relx * dx + rely * dy   # >0: robot on goal side of block
    perp = math.hypot(relx - along * dx, rely - along * dy)

    # Pre-push point: directly behind block relative to goal
    px, py = _clip(bx - dx * _PRE, by - dy * _PRE)

    # Aligned behind block: push toward goal
    if along < 0 and perp < 0.03 and rd < _PUSH_R:
        return (dx * _V, dy * _V)

    # Near block but misaligned: back off radially (no push while moving outward)
    if rd < _ZONE:
        if rd > 1e-9:
            ux, uy = relx / rd, rely / rd
        else:
            ux, uy = -dy, dx
        tx, ty = _clip(bx + ux * _ESC, by + uy * _ESC)
        return _toward(tx, ty, rx, ry)

    # Outside zone: route to pre-push point, detouring around the block if needed
    if _seg_dist((bx, by), (rx, ry), (px, py)) < _BLOCK_CLEAR:
        side = 1.0 if (dx * rely - dy * relx) >= 0 else -1.0
        lx, ly = -dy * side, dx * side
        wx, wy = _clip(bx + lx * _WP_LAT - dx * _WP_BACK,
                       by + ly * _WP_LAT - dy * _WP_BACK)
        if math.hypot(wx - rx, wy - ry) > 0.02:
            return _toward(wx, wy, rx, ry)

    return _toward(px, py, rx, ry)
