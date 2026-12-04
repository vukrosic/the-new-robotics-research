import os, sys
import numpy as np
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

GOALS = {
    'bottom burner': ([11, 12], [-0.88, -0.01]),
    'top burner': ([15, 16], [-0.92, -0.01]),
    'light switch': ([17, 18], [-0.69, -0.05]),
    'slide cabinet': ([19], [0.37]),
    'hinge cabinet': ([20, 21], [0.0, 1.45]),
    'microwave': ([22], [-0.75]),
    'kettle': ([23, 24, 25, 26, 27, 28, 29], [-0.23, 0.75, 1.62, 0.99, 0.0, 0.0, -0.06]),
}
FIXED_SITE = {'light switch': 'light_site', 'slide cabinet': 'slide_site',
              'hinge cabinet': 'hinge_site2', 'microwave': 'microhandle_site',
              'kettle': 'kettle_site'}
PREF = ['microwave', 'kettle', 'bottom burner', 'top burner', 'light switch',
        'slide cabinet', 'hinge cabinet']
PUSH = ('light switch', 'slide cabinet')

M = D = None
EE = None
A_LOC = C_LOC = None
BASE = None
HOME = None
SITE_OF = {}
JNT_OF = {}
S = {}


def _rod(v, k, th):
    k = k / (np.linalg.norm(k) + 1e-9)
    return v * np.cos(th) + np.cross(k, v) * np.sin(th) + k * np.dot(k, v) * (1 - np.cos(th))


def _nrm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def setup(llm=None):
    global M, D, EE, A_LOC, C_LOC, BASE, HOME
    from task_env import make_env
    env = make_env()
    env.reset(seed=0)
    M = env.unwrapped.model
    D = mujoco.MjData(M)
    D.qpos[:] = env.unwrapped.data.qpos
    HOME = D.qpos[:7].copy()
    mujoco.mj_kinematics(M, D)
    EE = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, 'end_effector')
    R = D.site_xmat[EE].reshape(3, 3)
    fing = [b for b in range(M.nbody) if 'finger' in (mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, b) or '').lower()]
    if len(fing) >= 2:
        f1, f2 = D.xpos[fing[0]], D.xpos[fing[1]]
        hand = D.xpos[M.body_parentid[fing[0]]]
        a_w = _nrm((f1 + f2) / 2 - hand)
        c_w = _nrm(f1 - f2)
        c_w = _nrm(c_w - a_w * np.dot(c_w, a_w))
        A_LOC = R.T @ a_w
        C_LOC = R.T @ c_w
    else:
        A_LOC = np.array([0, 0, 1.0]); C_LOC = np.array([0, 1.0, 0])
    BASE = D.xpos[1].copy()
    knobs = [mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, 'knob%d_site' % i) for i in range(1, 5)]
    for name, (idx, goal) in GOALS.items():
        if name == 'kettle':
            JNT_OF[name] = None
        else:
            gi = np.array(goal)
            main = idx[int(np.argmax(np.abs(gi)))]
            j = [jj for jj in range(M.njnt) if M.jnt_qposadr[jj] == main][0]
            JNT_OF[name] = (j, main, goal[idx.index(main)])
        if name in FIXED_SITE:
            SITE_OF[name] = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, FIXED_SITE[name])
        else:
            jp = D.xanchor[JNT_OF[name][0]]
            SITE_OF[name] = min(knobs, key=lambda s: np.linalg.norm(D.site_xpos[s] - jp))
    try:
        env.close()
    except Exception:
        pass
    reset()


def reset():
    S.clear()
    S.update(order=None, k=0, phase=0, t=0, done=set())


def _done(o, name):
    idx, goal = GOALS[name]
    q = np.array([o[i + 9] for i in idx])
    return np.linalg.norm(q - np.array(goal)) < 0.27


def _ctrl(pos_t, a_w, c_w, grip, kp=10.0):
    R = D.site_xmat[EE].reshape(3, 3)
    p = D.site_xpos[EE]
    ep = pos_t - p
    n = np.linalg.norm(ep)
    if n > 0.12:
        ep = ep / n * 0.12
    ra, rc = R @ A_LOC, R @ C_LOC
    eo = 0.5 * (np.cross(ra, a_w) + np.cross(rc, c_w))
    jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv))
    mujoco.mj_jacSite(M, D, jp, jr, EE)
    J = np.vstack([jp[:, :7], jr[:, :7]])
    v = np.concatenate([kp * ep, 4.0 * eo])
    Jp = J.T @ np.linalg.inv(J @ J.T + 0.01 * np.eye(6))
    dq = Jp @ v
    dq += (np.eye(7) - Jp @ J) @ (0.5 * (HOME - D.qpos[:7]))
    m = np.max(np.abs(dq))
    if m > 1.0:
        dq = dq / m
    return list(dq) + [grip, grip], np.linalg.norm(pos_t - p), np.linalg.norm(eo)


def _next(ret):
    S['k'] += 1; S['phase'] = 0; S['t'] = 0; S['ret'] = ret


def act(obs):
    if M is None:
        setup()
    o = np.asarray(obs['observation'], dtype=float)
    D.qpos[:9] = o[:9]
    D.qpos[9:30] = o[18:39]
    mujoco.mj_kinematics(M, D)
    mujoco.mj_comPos(M, D)
    if S['order'] is None:
        g = list(obs['goal'])
        S['order'] = [n for n in PREF if n in g]
    for nm in S['order']:
        if _done(o, nm):
            S['done'].add(nm)
    order = S['order']
    while S['k'] < len(order) and order[S['k']] in S['done'] and S['phase'] in (0, 1):
        S['k'] += 1; S['phase'] = 0; S['t'] = 0
    if S['k'] >= len(order):
        return [0.0] * 9
    name = order[S['k']]
    site = SITE_OF[name]
    sp = D.site_xpos[site].copy()
    ee = D.site_xpos[EE].copy()
    S['t'] += 1
    ph, t = S['phase'], S['t']
    knob = 'burner' in name
    kettle = name == 'kettle'
    push = name in PUSH
    fin = name in S['done']

    if ph == 0:
        if kettle:
            a = np.array([0, 0, -1.0]); c = np.array([1.0, 0, 0])
        elif knob:
            j = JNT_OF[name][0]
            a = _nrm(D.xaxis[j].copy())
            if np.dot(a, sp - BASE) < 0:
                a = -a
            c = _nrm(np.cross(a, [0, 0, 1.0]))
        else:
            h = sp - BASE; h[2] = 0
            a = _nrm(h)
            c = _nrm(np.cross(a, [0, 0, 1.0]))
        S.update(a=a, c=c, phase=1, t=0)
        if push:
            j, qi, g = JNT_OF[name]
            q = o[qi + 9]
            jp = np.zeros((3, M.nv))
            mujoco.mj_jacSite(M, D, jp, None, site)
            d = jp[:, M.jnt_dofadr[j]] * np.sign(g - q)
            d = d - a * np.dot(d, a)
            S['d'] = _nrm(d)
        ph, t = 1, 0
    a, c = S['a'], S['c']

    # ---------- kettle: push across stovetop ----------
    if kettle:
        kp = o[32:35]
        gp = np.array([-0.23, 0.75, 1.62])
        dxy = gp[:2] - kp[:2]
        dist = np.linalg.norm(dxy)
        dr = np.array([dxy[0], dxy[1], 0]) / (dist + 1e-9)
        if dist < 0.03:
            dr = np.array([0, 1.0, 0])
        behind = kp - dr * 0.12
        if ph == 1:
            tgt = np.array([behind[0], behind[1], kp[2] + 0.30])
            out, e, eo = _ctrl(tgt, a, c, -1.0)
            if (e < 0.03 and eo < 0.15) or t > 60:
                S['phase'], S['t'] = 2, 0
            return out
        if ph == 2:
            tgt = np.array([behind[0], behind[1], kp[2] + 0.07])
            out, e, _ = _ctrl(tgt, a, c, -1.0)
            if e < 0.02 or t > 35:
                S['phase'], S['t'] = 4, 0
            return out
        if ph == 4:
            lat = kp - dr * 0.09
            tgt = np.array([lat[0], lat[1], kp[2] + 0.07]) + dr * min(0.05, dist + 0.02)
            out, _, _ = _ctrl(tgt, a, c, -1.0, kp=6.0)
            if fin or dist < 0.02 or t > 130:
                _next(ee + np.array([0, -0.10, 0.20]))
            return out
        return [0.0] * 9

    # ---------- side push (light, slide) ----------
    if push:
        d = S['d']
        if ph == 1:
            tgt = sp - d * 0.07 - a * 0.12
            out, e, eo = _ctrl(tgt, a, c, -1.0)
            if (e < 0.025 and eo < 0.12) or t > 60:
                S['phase'], S['t'] = 2, 0
            return out
        if ph == 2:
            tgt = sp - d * 0.07 + a * 0.01
            out, e, _ = _ctrl(tgt, a, c, -1.0)
            if e < 0.015 or t > 30:
                S['phase'], S['t'] = 4, 0
                S['depth'] = np.dot(ee, a)
            return out
        if ph == 4:
            tgt = ee + d * 0.06
            tgt = tgt + a * (S['depth'] - np.dot(tgt, a))
            out, _, _ = _ctrl(tgt, a, c, -1.0, kp=8.0)
            if fin or t > 90:
                _next(ee - a * 0.14)
            return out
        return [0.0] * 9

    # ---------- grasp-based (knobs, microwave, hinge) ----------
    if ph == 1:
        out, e, eo = _ctrl(sp - a * 0.10, a, c, 1.0)
        if (e < 0.02 and eo < 0.1) or t > 60:
            S['phase'], S['t'] = 2, 0
        return out
    if ph == 2:
        out, e, eo = _ctrl(sp + a * 0.01, a, c, 1.0)
        if e < 0.012 or t > 30:
            S['phase'], S['t'] = 3, 0
            S['q0'] = o[JNT_OF[name][1] + 9]
            S['grasp'] = ee.copy()
        return out
    if ph == 3:
        out, _, _ = _ctrl(S['grasp'], a, c, -1.0)
        if t > 8:
            S['phase'], S['t'] = 4, 0
        return out
    if ph == 4:
        j, qi, g = JNT_OF[name]
        q = o[qi + 9]
        if knob:
            sgn = np.sign(g - S['q0'])
            th = (q - S['q0']) + sgn * 0.5
            axw = _nrm(D.xaxis[j])
            out, _, _ = _ctrl(S['grasp'], a, _rod(c, axw, th), -1.0)
        else:
            jp = np.zeros((3, M.nv))
            mujoco.mj_jacSite(M, D, jp, None, site)
            d = _nrm(jp[:, M.jnt_dofadr[j]] * np.sign(g - q))
            tgt = sp + d * 0.07
            out, _, _ = _ctrl(tgt, a, c, -1.0)
        if fin or t > 120:
            S['phase'], S['t'] = 5, 0
            S['grasp'] = ee.copy()
        return out
    if ph == 5:
        out, _, _ = _ctrl(S['grasp'], a, c, 1.0)
        if t > 5:
            hz = np.array([0, 0, 0.03])
            ra = D.site_xmat[EE].reshape(3, 3) @ A_LOC
            _next(ee - ra * 0.14 + hz)
        return out
    return [0.0] * 9


_orig_act = act


def act(obs):  # noqa: F811
    # retreat waypoint between chores
    if M is not None and S.get('ret') is not None and S.get('phase') == 0:
        o = np.asarray(obs['observation'], dtype=float)
        D.qpos[:9] = o[:9]
        D.qpos[9:30] = o[18:39]
        mujoco.mj_kinematics(M, D)
        mujoco.mj_comPos(M, D)
        R = D.site_xmat[EE].reshape(3, 3)
        S['rt'] = S.get('rt', 0) + 1
        out, e, _ = _ctrl(S['ret'], R @ A_LOC, R @ C_LOC, 1.0)
        if e < 0.03 or S['rt'] > 20:
            S['ret'] = None; S['rt'] = 0
        return out
    return _orig_act(obs)
