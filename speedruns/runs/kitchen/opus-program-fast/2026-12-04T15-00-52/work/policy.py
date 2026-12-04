import numpy as np, mujoco, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from task_env import make_env

GOALS = {'bottom burner': ([11, 12], [-0.88, -0.01]), 'top burner': ([15, 16], [-0.92, -0.01]),
         'light switch': ([17, 18], [-0.69, -0.05]), 'slide cabinet': ([19], [0.37]),
         'hinge cabinet': ([20, 21], [0.0, 1.45]), 'microwave': ([22], [-0.75]),
         'kettle': ([23, 24, 25, 26, 27, 28, 29], [-0.23, 0.75, 1.62, 0.99, 0.0, 0.0, -0.06])}
MAIN = {'bottom burner': 11, 'top burner': 15, 'light switch': 17, 'slide cabinet': 19,
        'hinge cabinet': 21, 'microwave': 22, 'kettle': 23}
SITES = ['knob1_site', 'knob2_site', 'knob3_site', 'knob4_site', 'light_site', 'slide_site',
         'hinge_site1', 'hinge_site2', 'microhandle_site', 'kettle_site']
_env = make_env(); M = _env.unwrapped.model; D = mujoco.MjData(M)
EE = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, 'end_effector')

def _jnt(qadr):
    for j in range(M.njnt):
        if M.jnt_qposadr[j] == qadr: return j
JNT = {c: _jnt(a) for c, a in MAIN.items()}

def _site(c):
    jb = M.jnt_bodyid[JNT[c]]
    for s in SITES:
        sid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, s); b = M.site_bodyid[sid]
        while b > 0:
            if b == jb: return sid
            b = M.body_parentid[b]
    return mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, 'kettle_site')
SITE = {c: _site(c) for c in MAIN}

def rot(a, t):
    a = a / (np.linalg.norm(a) + 1e-9); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

def load(o):
    D.qpos[:9] = o[:9]; D.qpos[9:30] = o[18:39]
    mujoco.mj_kinematics(M, D); mujoco.mj_comPos(M, D)

def ik(pt, Rt):
    pe = D.site_xpos[EE].copy(); Re = D.site_xmat[EE].reshape(3, 3)
    ep = pt - pe; er = 0.5 * sum(np.cross(Re[:, i], Rt[:, i]) for i in range(3))
    n = np.linalg.norm(ep)
    if n > 0.15: ep *= 0.15 / n
    jp = np.zeros((3, M.nv)); jr = np.zeros((3, M.nv)); mujoco.mj_jacSite(M, D, jp, jr, EE)
    J = np.vstack([jp, jr])[:, :7]; e = np.concatenate([10 * ep, 4 * er])
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
    return np.clip(dq, -1, 1), np.linalg.norm(pt - pe)

def done(o, c):
    idx, g = GOALS[c]; return np.linalg.norm(o[np.array(idx) + 9] - np.array(g)) < 0.22

S = {}
def reset():
    S.clear(); S.update(order=None, k=0, ph=0, t=0, R0=None, rel=None, ct=0, done=set())

def act(obs):
    o = np.asarray(obs['observation'], float)
    if not S: reset()
    if S['order'] is None: S['order'] = list(obs['goal'])
    load(o)
    if S['R0'] is None: S['R0'] = D.site_xmat[EE].reshape(3, 3).copy()
    for c in S['order']:
        if done(o, c): S['done'].add(c)
    while S['k'] < len(S['order']) and S['order'][S['k']] in S['done'] and S['ph'] < 3:
        S['k'] += 1; S['ph'] = 0; S['t'] = 0; S['ct'] = 0
    if S['k'] >= len(S['order']): return [0.0] * 9
    c = S['order'][S['k']]; S['t'] += 1; S['ct'] += 1
    knob = 'burner' in c; kettle = c == 'kettle'
    Rg = rot(np.array([1., 0, 0]), np.pi / 2) @ S['R0'] if knob else S['R0']
    sp = D.site_xpos[SITE[c]].copy()
    off = np.array([0, 0, 0.12]) if kettle else np.array([0, -0.12, 0])
    j = JNT[c]; b = M.jnt_bodyid[j]
    pb = D.xpos[b].copy(); Rb = D.xmat[b].reshape(3, 3).copy()
    fing = 1.0; ph = S['ph']
    if ph == 0:
        dq, e = ik(sp + off + np.array([0, 0, 0.03 if not kettle else 0]), Rg)
        if e < 0.025 or S['t'] > 40: S['ph'], S['t'] = 1, 0
    elif ph == 1:
        dq, e = ik(sp + (np.array([0, 0, 0.01]) if kettle else 0), Rg)
        if e < 0.015 or S['t'] > 30: S['ph'], S['t'] = 2, 0
    elif ph == 2:
        dq, _ = ik(sp, Rg); fing = -1.0
        if S['t'] > 6:
            Re = D.site_xmat[EE].reshape(3, 3)
            S['rel'] = (Rb.T @ (D.site_xpos[EE] - pb), Rb.T @ Re, pb.copy()); S['ph'], S['t'] = 3, 0
    elif ph == 3:
        fing = -1.0; rp, rR, pb0 = S['rel']
        if kettle:
            gp = np.array(GOALS[c][1][:3])
            if S['t'] < 12: pt = pb0 + np.array([0, 0, 0.12])
            elif S['t'] < 35: pt = np.array([gp[0], gp[1], pb0[2] + 0.12])
            else: pt = gp + np.array([0, 0, 0.01])
            pb2, Rb2 = pt, Rb
        else:
            q = o[MAIN[c] + 9]; g = GOALS[c][1][GOALS[c][0].index(MAIN[c])]
            dl = float(np.clip(g - q, -0.3, 0.3))
            a = Rb @ M.jnt_axis[j]
            if M.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                pb2, Rb2 = pb + a * dl, Rb
            else:
                anc = pb + Rb @ M.jnt_pos[j]; R = rot(a, dl)
                pb2, Rb2 = anc + R @ (pb - anc), R @ Rb
        dq, _ = ik(pb2 + Rb2 @ rp, Rb2 @ rR)
        if c in S['done'] or S['ct'] > 95 or (kettle and S['t'] > 50): S['ph'], S['t'] = 4, 0
    else:
        pe = D.site_xpos[EE].copy()
        back = np.array([0, 0, 0.08]) if kettle else np.array([0, -0.08, 0.03])
        dq, _ = ik(pe + back, D.site_xmat[EE].reshape(3, 3).copy())
        if S['t'] > 6:
            S['k'] += 1; S['ph'] = 0; S['t'] = 0; S['ct'] = 0
    return list(np.concatenate([dq, [fing, fing]]))
