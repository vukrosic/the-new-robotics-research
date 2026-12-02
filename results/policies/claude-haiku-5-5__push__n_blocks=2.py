# Policy written by claude-haiku-5-5 for env 'push' via harnesses/llm_writes_code.py
# Design attempts: [{'attempt': 1, 'design_success': False, 'design_score': 0.0, 'error': None}, {'attempt': 2, 'design_success': True, 'design_score': 1.0, 'error': None}]

import math
import numpy as np

_R_ROBOT = 0.025
_R_BLOCK = 0.05
_SPEED = 0.02
_DONE = 0.03                      # internal "block at goal" threshold (success tol is 0.05)
_CONTACT = _R_ROBOT + _R_BLOCK    # robot centre to block centre at contact (0.075)
_REAR = 0.20                      # approach waypoint distance behind block
_CLEAR = _CONTACT + 0.02          # min robot-centre to block-centre distance on paths
_SIDE = 0.15                      # detour offset around a block
_LO = _R_ROBOT
_HI = 1.0 - _R_ROBOT

_cur = None


def _clamp(p):
    return (min(max(p[0], _LO), _HI), min(max(p[1], _LO), _HI))


def _unit(v):
    n = math.hypot(v[0], v[1])
    if n < 1e-9:
        return (1.0, 0.0)
    return (v[0] / n, v[1] / n)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _seg_dist(a, b, p):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return _dist(a, p)
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2
    t = min(max(t, 0.0), 1.0)
    return _dist((a[0] + t * dx, a[1] + t * dy), p)


def _route(R, T, obs):
    # Straight to T if clear of all obstacles; otherwise one waypoint around an obstacle.
    if all(_seg_dist(R, T, o) > _CLEAR for o in obs):
        return T
    best, best_len = T, float('inf')
    for O in obs:
        for k in range(8):
            a = k * math.pi / 4.0
            w = _clamp((O[0] + _SIDE * math.cos(a), O[1] + _SIDE * math.sin(a)))
            if any(_dist(w, o) <= _CLEAR for o in obs):
                continue
            if all(_seg_dist(R, w, o) > _CLEAR and _seg_dist(w, T, o) > _CLEAR for o in obs):
                L = _dist(R, w) + _dist(w, T)
                if L < best_len:
                    best, best_len = w, L
    return best


def _move_toward(R, T):
    dx, dy = T[0] - R[0], T[1] - R[1]
    n = math.hypot(dx, dy)
    if n <= _SPEED:
        return (dx, dy)
    return (dx / n * _SPEED, dy / n * _SPEED)


def _plan(Bk, Gk):
    u = _unit((Gk[0] - Bk[0], Gk[1] - Bk[1]))
    P = _clamp((Bk[0] - u[0] * _CONTACT, Bk[1] - u[1] * _CONTACT))
    Q = _clamp((Bk[0] - u[0] * _REAR, Bk[1] - u[1] * _REAR))
    return u, P, Q


def _cost(R, k, B, G):
    u, P, Q = _plan(B[k], G[k])
    w = _route(R, Q, [B[1 - k], B[k]])
    return _dist(R, w) + _dist(w, Q) + _dist(Q, P)


def policy(obs):
    global _cur
    if obs['step'] == 0:
        _cur = None
    R = (obs['robot_x'], obs['robot_y'])
    B = [(obs['block1_x'], obs['block1_y']), (obs['block2_x'], obs['block2_y'])]
    G = [(obs['goal1_x'], obs['goal1_y']), (obs['goal2_x'], obs['goal2_y'])]

    done = [_dist(B[k], G[k]) < _DONE for k in range(2)]
    if done[0] and done[1]:
        return (0.0, 0.0)

    if _cur is None or done[_cur]:
        cands = [k for k in range(2) if not done[k]]
        if len(cands) == 1:
            _cur = cands[0]
        else:
            _cur = min(cands, key=lambda k: _cost(R, k, B, G))

    i = _cur
    j = 1 - i
    u, P, Q = _plan(B[i], G[i])

    rel = (B[i][0] - R[0], B[i][1] - R[1])
    along = rel[0] * u[0] + rel[1] * u[1]          # >0 : robot is behind block
    lat = -rel[0] * u[1] + rel[1] * u[0]           # lateral offset from push line
    dR = math.hypot(rel[0], rel[1])

    # Robot on the push line behind the block: push, or line up on the push point.
    if along > 0.0 and abs(lat) < 0.02 and dR < _REAR + 0.03:
        if dR < 0.12 and abs(lat) < 0.012:
            return (u[0] * _SPEED, u[1] * _SPEED)
        return _move_toward(R, P)

    # Too close but not behind on the line: back off radially before routing.
    if dR < 0.12:
        away = _unit((R[0] - B[i][0], R[1] - B[i][1]))
        return _move_toward(R, _clamp((B[i][0] + away[0] * 0.13, B[i][1] + away[1] * 0.13)))

    # Route to the rear approach point, avoiding both blocks.
    T = _route(R, Q, [B[j], B[i]])
    return _move_toward(R, T)
