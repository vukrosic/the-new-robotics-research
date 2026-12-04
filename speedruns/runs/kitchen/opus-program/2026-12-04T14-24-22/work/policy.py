"""FrankaKitchen-v1 controller: setup-time plan search + deterministic replay.

Changes vs previous version:
- every non-final chore ends with release -> retreat -> joint-space return to the
  home pose, so a variant validated from the start state transfers to chains;
- knob 'kpush' primitive (fingertip pushes the knob grip around the joint axis);
- random / perturbed variant search for chores whose listed variants fail;
- replay correction only on large filtered deviations; gc frozen after setup;
- sim copy steps through the wrapped env if the unwrapped dt is not 0.08 s.
"""
import os
import sys
import gc
import math
import time
import itertools

import numpy as np
import mujoco

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

DT = 0.08
MAXT = 398
CHORE_IDX = {
    'bottom burner': [11, 12],
    'top burner': [15, 16],
    'light switch': [17, 18],
    'slide cabinet': [19],
    'hinge cabinet': [20, 21],
    'microwave': [22],
    'kettle': [23, 24, 25, 26, 27, 28, 29],
}
CHORE_GOAL = {
    'bottom burner': np.array([-0.88, -0.01]),
    'top burner': np.array([-0.92, -0.01]),
    'light switch': np.array([-0.69, -0.05]),
    'slide cabinet': np.array([0.37]),
    'hinge cabinet': np.array([0.0, 1.45]),
    'microwave': np.array([-0.75]),
    'kettle': np.array([-0.23, 0.75, 1.62, 0.99, 0.0, 0.0, -0.06]),
}
CHORES = list(CHORE_IDX.keys())
KGOAL = np.array([-0.23, 0.75, 1.62])
RANK = ['microwave', 'kettle', 'bottom burner', 'top burner',
        'light switch', 'slide cabinet', 'hinge cabinet']
KNOBS = ['knob1_site', 'knob2_site', 'knob3_site', 'knob4_site']
SITE_CAND = {
    'bottom burner': KNOBS,
    'top burner': KNOBS,
    'light switch': ['light_site'],
    'slide cabinet': ['slide_site'],
    'hinge cabinet': ['hinge_site2', 'hinge_site1'],
    'microwave': ['microhandle_site'],
}
FALLBACK_SITE = {
    'bottom burner': 'knob2_site',
    'top burner': 'knob4_site',
    'hinge cabinet': 'hinge_site2',
}
KIND = {
    'bottom burner': 'grasp', 'top burner': 'grasp', 'hinge cabinet': 'grasp',
    'microwave': 'grasp', 'light switch': 'push', 'slide cabinet': 'push',
    'kettle': 'kettle',
}
LEAD = {
    'bottom burner': 0.35, 'top burner': 0.35, 'light switch': 0.35,
    'slide cabinet': 0.08, 'hinge cabinet': 0.25, 'microwave': 0.25,
}
_KNOB_V = [{'th': 0, 'depth': 0.01},
           {'kind': 'kpush', 'phi': 90, 'rr': 0.02, 'depth': -0.01, 'r': 0.03},
           {'th': 90, 'depth': 0.01},
           {'kind': 'kpush', 'phi': -90, 'rr': 0.02, 'depth': -0.01, 'r': 0.03},
           {'kind': 'kpush', 'phi': 0, 'rr': 0.02, 'depth': -0.01, 'r': 0.03},
           {'kind': 'kpush', 'phi': 180, 'rr': 0.02, 'depth': -0.01, 'r': 0.03},
           {'th': 0, 'depth': 0.025}, {'th': 90, 'depth': 0.025},
           {'th': 45, 'depth': 0.015}, {'th': -45, 'depth': 0.015},
           {'kind': 'kpush', 'phi': 90, 'rr': 0.03, 'depth': -0.02, 'r': 0.03},
           {'kind': 'kpush', 'phi': -90, 'rr': 0.03, 'depth': -0.02, 'r': 0.03},
           {'th': 0, 'depth': 0.0}, {'th': 90, 'depth': 0.0},
           {'th': 0, 'depth': 0.015, 'lead': 0.6}, {'th': 90, 'depth': 0.015, 'lead': 0.6}]
_DOOR_V = [{'th': 0, 'depth': 0.0}, {'th': 0, 'depth': 0.015},
           {'th': 90, 'depth': 0.0}, {'th': 90, 'depth': 0.015},
           {'th': 0, 'depth': 0.0, 'lead': 0.4}, {'th': 0, 'depth': 0.03},
           {'th': 0, 'depth': -0.01}, {'th': 90, 'depth': 0.03},
           {'th': 0, 'depth': 0.015, 'lead': 0.15}]
_PUSH_V = [{'r': 0.04}, {'r': 0.04, 'depth': 0.02}, {'r': 0.06},
           {'r': 0.06, 'depth': -0.015}, {'r': 0.04, 'depth': 0.01, 'dz': 0.015},
           {'r': 0.04, 'depth': 0.01, 'dz': -0.015}, {'r': 0.03, 'depth': 0.03},
           {'r': 0.08, 'depth': 0.0}]
_KETTLE_V = [{'mode': 'pushf', 'frac': 0.35}, {'mode': 'pushd', 'frac': 0.4},
             {'mode': 'site', 'c': 'x'}, {'mode': 'site', 'c': 'y'},
             {'mode': 'pushf', 'frac': 0.5}, {'mode': 'pushd', 'frac': 0.25},
             {'mode': 'top', 'c': 'x'}, {'mode': 'top', 'c': 'y'},
             {'mode': 'pushf', 'frac': 0.2}]
VARIANTS = {
    'bottom burner': [dict(v) for v in _KNOB_V],
    'top burner': [dict(v) for v in _KNOB_V],
    'hinge cabinet': [dict(v) for v in _DOOR_V],
    'microwave': [dict(v) for v in _DOOR_V],
    'light switch': [dict(v) for v in _PUSH_V],
    'slide cabinet': [dict(v) for v in _PUSH_V],
    'kettle': [dict(v) for v in _KETTLE_V],
}
DEFAULT_VAR = {k: dict(v[0]) for k, v in VARIANTS.items()}
CAP = {c: 170 for c in CHORES}
CAP['hinge cabinet'] = 210

KP, KR, KI = 5.0, 4.0, 3.0
LAM2 = 0.003
DONE_TOL = 0.28

_PARAMS = {}
_VRANK = {c: list(range(len(VARIANTS[c]))) for c in CHORES}
_ASUCC = {c: False for c in CHORES}
_STEPS = {c: 999 for c in CHORES}
_PLANS = {}
_FB = {'k': 1.0, 'dz': 0.04}


def _norm(v):
    return float(np.linalg.norm(v))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _axrot(ax, ang):
    ax = _unit(np.asarray(ax, float))
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def chore_dist(qpos, ch):
    return float(np.linalg.norm(np.asarray(qpos)[CHORE_IDX[ch]] - CHORE_GOAL[ch]))


def _rotvec(R):
    c = (np.trace(R) - 1.0) / 2.0
    c = min(1.0, max(-1.0, c))
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    if ang < 1e-6:
        return 0.5 * v
    if s > 1e-6 and ang < math.pi - 1e-3:
        return v / s * ang
    M = (R + np.eye(3)) / 2.0
    i = int(np.argmax(np.diag(M)))
    ax = M[:, i] / math.sqrt(max(M[i, i], 1e-12))
    return _unit(ax) * ang


def _frame(a, c_hint, xref):
    z = _unit(np.asarray(a, float))
    ch = np.asarray(c_hint, float)
    x = ch - (ch @ z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0, 0])
        if np.linalg.norm(x) < 1e-6:
            x = np.cross(z, [0, 1.0, 0])
    x = _unit(x)
    if x @ xref < 0:
        x = -x
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


class World:
    def __init__(self):
        from task_env import make_env
        self.env = make_env()
        u = self.env.unwrapped
        m = self.m = u.model
        try:
            self.env.reset(seed=0)
        except Exception:
            u.reset(seed=0)
        self.q0 = np.array(u.data.qpos, dtype=float).copy()
        self.nq = m.nq
        self.d = mujoco.MjData(m)
        self.d2 = mujoco.MjData(m)
        d = self.d
        d.qpos[:] = self.q0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        # choose stepping function with the eval physics (0.08 s per step)
        self.use_wrapped = False
        try:
            dtu = None
            re = getattr(u, 'robot_env', None)
            if re is not None and hasattr(re, 'frame_skip'):
                dtu = float(re.model.opt.timestep) * float(re.frame_skip)
            elif hasattr(u, 'frame_skip'):
                dtu = float(m.opt.timestep) * float(u.frame_skip)
            elif hasattr(u, 'dt'):
                dtu = float(u.dt)
            if dtu is not None and abs(dtu - DT) > 1e-6:
                self.use_wrapped = True
        except Exception:
            self.use_wrapped = False

        jq = np.array(m.jnt_qposadr)
        self.jq = jq
        self.arm_j = [int(np.where(jq == i)[0][0]) for i in range(7)]
        self.arm_dof = [int(m.jnt_dofadr[j]) for j in self.arm_j]
        self.arm_qadr = [int(m.jnt_qposadr[j]) for j in self.arm_j]
        rng = np.array(m.jnt_range)[self.arm_j]
        lim = np.array(m.jnt_limited)[self.arm_j].astype(bool)
        self.jlo = np.where(lim & (rng[:, 0] < rng[:, 1]), rng[:, 0], -1e9)
        self.jhi = np.where(lim & (rng[:, 0] < rng[:, 1]), rng[:, 1], 1e9)
        self.qnom = self.q0[self.arm_qadr].copy()
        self.base = d.xpos[int(m.jnt_bodyid[self.arm_j[0]])].copy()

        fj = [int(np.where(jq == 7)[0][0]), int(np.where(jq == 8)[0][0])]
        fb = [int(m.jnt_bodyid[j]) for j in fj]
        self.hand = int(m.body_parentid[fb[0]])
        gb = np.array(m.geom_bodyid)
        pts = []
        fgeoms = []
        for b in fb:
            gs = list(np.where(gb == b)[0])
            fgeoms += gs
            if gs:
                pts.append(np.mean(d.geom_xpos[gs], axis=0))
            else:
                pts.append(d.xpos[b].copy())
        p1, p2 = pts
        h = d.xpos[self.hand].copy()
        Rh = d.xmat[self.hand].reshape(3, 3).copy()
        mid = 0.5 * (p1 + p2)
        a = mid - h
        if np.linalg.norm(a) < 1e-4:
            a = Rh[:, 2].copy()
        a = _unit(a)
        c = p1 - p2
        c = c - (c @ a) * a
        if np.linalg.norm(c) < 1e-5:
            c = Rh[:, 1] - (Rh[:, 1] @ a) * a
        c = _unit(c)
        tip = None
        try:
            for g in fgeoms:
                R = d.geom_xmat[g].reshape(3, 3)
                ab = np.array(m.geom_aabb[g])
                cw = d.geom_xpos[g] + R @ ab[:3]
                ext = np.abs(R.T @ a) @ ab[3:]
                val = cw @ a + ext
                tip = val if tip is None else max(tip, val)
        except Exception:
            tip = None
        if tip is None:
            off = 0.01
        else:
            off = float(np.clip(tip - 0.012 - mid @ a, -0.02, 0.06))
        tool = mid + off * a
        self.tool_l = Rh.T @ (tool - h)
        xl = Rh.T @ c
        zl = Rh.T @ a
        yl = np.cross(zl, xl)
        self.R_ht = np.column_stack([xl, yl, zl])

        def sid(name):
            try:
                return int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name))
            except Exception:
                return -1

        def is_desc(b, anc):
            while True:
                if b == anc:
                    return True
                if b == 0:
                    return False
                b = int(m.body_parentid[b])

        self.cinfo = {}
        for ch in CHORES:
            if ch == 'kettle':
                continue
            idxs = list(CHORE_IDX[ch])
            goals = CHORE_GOAL[ch]
            order = sorted(range(len(idxs)),
                           key=lambda k: -abs(goals[k] - self.q0[idxs[k]]))
            found = None
            for k in order:
                qi = idxs[k]
                js = np.where(jq == qi)[0]
                if len(js) == 0:
                    continue
                jid = int(js[0])
                B = int(m.jnt_bodyid[jid])
                for nm in SITE_CAND[ch]:
                    s = sid(nm)
                    if s >= 0 and is_desc(int(m.site_bodyid[s]), B):
                        found = (qi, jid, s)
                        break
                if found:
                    break
            if not found:
                qi = idxs[order[0]]
                js = np.where(jq == qi)[0]
                if len(js) == 0:
                    continue
                jid = int(js[0])
                s = sid(FALLBACK_SITE.get(ch, SITE_CAND[ch][0]))
                if s < 0:
                    best = None
                    bp = d.xpos[int(m.jnt_bodyid[jid])]
                    for nm in SITE_CAND[ch]:
                        ss = sid(nm)
                        if ss >= 0:
                            dd = _norm(d.site_xpos[ss] - bp)
                            if best is None or dd < best[0]:
                                best = (dd, ss)
                    if best is None:
                        continue
                    s = best[1]
                found = (qi, jid, s)
            self.cinfo[ch] = found

        self.ksite = sid('kettle_site')
        kj = np.where(jq == 23)[0]
        self.kbody = int(m.jnt_bodyid[int(kj[0])]) if len(kj) else -1
        self.kgeoms = []
        if self.kbody >= 0:
            for g in range(m.ngeom):
                if is_desc(int(m.geom_bodyid[g]), self.kbody):
                    self.kgeoms.append(g)

    def goal_of(self, qi):
        for ch, idx in CHORE_IDX.items():
            if qi in idx:
                return float(CHORE_GOAL[ch][idx.index(qi)])
        return 0.0

    def set_state(self, qpos):
        n = min(len(qpos), self.nq)
        self.d.qpos[:n] = qpos[:n]
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def tool(self):
        Rh = self.d.xmat[self.hand].reshape(3, 3)
        p = self.d.xpos[self.hand] + Rh @ self.tool_l
        return p.copy(), (Rh @ self.R_ht).copy()

    def site_at(self, s, adr, val):
        d2 = self.d2
        d2.qpos[:] = self.d.qpos
        d2.qpos[adr] = val
        mujoco.mj_kinematics(self.m, d2)
        return d2.site_xpos[s].copy(), d2.site_xmat[s].reshape(3, 3).copy()

    def kettle_box(self):
        d = self.d
        lo = np.full(3, 1e9)
        hi = np.full(3, -1e9)
        tops = []
        for g in self.kgeoms:
            R = d.geom_xmat[g].reshape(3, 3)
            try:
                ab = np.array(self.m.geom_aabb[g])
                cw = d.geom_xpos[g] + R @ ab[:3]
                ext = np.abs(R) @ ab[3:]
            except Exception:
                cw = d.geom_xpos[g].copy()
                r = float(self.m.geom_rbound[g])
                ext = np.array([r, r, r])
            lo = np.minimum(lo, cw - ext)
            hi = np.maximum(hi, cw + ext)
            tops.append((cw[2] + ext[2], cw))
        kpos = d.qpos[23:26].copy()
        if not tops:
            lo = kpos - np.array([0.08, 0.08, 0.0])
            hi = kpos + np.array([0.08, 0.08, 0.2])
            return lo, hi, kpos[:2].copy()
        zt = max(t[0] for t in tops)
        sel = [t[1] for t in tops if t[0] >= zt - 0.015]
        hxy = np.mean(np.array(sel), axis=0)[:2]
        return lo, hi, hxy

    def ik(self, p, R, pd, Rd, vmax, wmax, integ, use_int):
        e = pd - p
        v = KP * e
        if use_int:
            if _norm(e) < 0.05:
                integ += e * DT
                np.clip(integ, -0.03, 0.03, out=integ)
            v = v + KI * integ
        n = _norm(v)
        if n > vmax:
            v *= vmax / max(n, 1e-9)
        w = KR * _rotvec(Rd @ R.T)
        n = _norm(w)
        if n > wmax:
            w *= wmax / max(n, 1e-9)
        m, d = self.m, self.d
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, jr, p, self.hand)
        J = np.vstack([jp[:, self.arm_dof], jr[:, self.arm_dof]])
        A = J @ J.T + LAM2 * np.eye(6)
        x = np.concatenate([v, w])
        dq = J.T @ np.linalg.solve(A, x)
        N = np.eye(7) - J.T @ np.linalg.solve(A, J)
        q = d.qpos[self.arm_qadr]
        dq = dq + N @ (0.5 * (self.qnom - q))
        for i in range(7):
            if q[i] < self.jlo[i] + 0.05 and dq[i] < 0:
                dq[i] = 0.0
            if q[i] > self.jhi[i] - 0.05 and dq[i] > 0:
                dq[i] = 0.0
        s = float(np.max(np.abs(dq)))
        if s > 1.0:
            dq = dq / s
        return dq


class Controller:
    def __init__(self, W, params, retry=True, exact=False, go_home=True):
        self.W = W
        self.params = params
        self.retry = retry
        self.exact = exact
        self.go_home = go_home
        self.reset()

    def reset(self):
        self.qf = None
        self.plan = None
        self.ci = -1
        self.phase = 'idle'
        self.pt = 0
        self.t = 0
        self.done = set()
        self.retried = set()
        self.integ = np.zeros(3)
        self.spec = None
        self.qpos = None

    def start(self, chores):
        self.plan = list(chores)
        self.ci = -1
        self.next_chore()

    def goto(self, ph):
        self.phase = ph
        self.pt = 0
        self.integ[:] = 0.0

    def next_chore(self):
        W = self.W
        while True:
            self.ci += 1
            if self.ci >= len(self.plan):
                self.phase = 'hold'
                self.spec = None
                return
            ch = self.plan[self.ci]
            if ch in self.done:
                continue
            if KIND[ch] != 'kettle' and ch not in W.cinfo:
                continue
            try:
                self.spec = self.build_spec(ch)
            except Exception:
                continue
            p, _ = W.tool()
            pre = self.spec['pre']
            if _norm(p - pre) > 0.35:
                mid = 0.5 * (p + pre)
                u = W.base - mid
                u[2] = 0.0
                u = _unit(u)
                self.spec['via'] = mid + 0.15 * u
                self.goto('via')
            else:
                self.goto('pre')
            return

    def build_spec(self, ch):
        W = self.W
        d = W.d
        var = dict(self.params.get(ch, DEFAULT_VAR[ch]))
        kind = var.get('kind', KIND[ch])
        p, R = W.tool()
        z = np.array([0.0, 0.0, 1.0])
        sp = {'ch': ch, 'kind': kind, 'best': 1e9, 'imp': 0}
        if kind == 'kpush':
            qi, jid, s = W.cinfo[ch]
            if int(W.m.jnt_type[jid]) != 3:
                raise ValueError('not hinge')
            anc = np.array(d.xanchor[jid], dtype=float)
            ax = _unit(np.array(d.xaxis[jid], dtype=float))
            q = float(d.qpos[qi])
            g = W.goal_of(qi)
            sg = 1.0 if g >= q else -1.0
            ps = d.site_xpos[s].copy()
            a = ax.copy()
            if a @ (ps - W.base) < 0:
                a = -a
            h = np.cross(z, a)
            if _norm(h) < 1e-6:
                h = np.cross(a, [1.0, 0.0, 0.0])
            h = _unit(h)
            vv = np.cross(a, h)
            phi = math.radians(float(var.get('phi', 90.0)))
            uu = math.cos(phi) * h + math.sin(phi) * vv
            pk = ps + float(var.get('rr', 0.02)) * uu + float(var.get('depth', -0.01)) * a
            pk2 = anc + _axrot(ax, sg * 0.05) @ (pk - anc)
            t = pk2 - pk
            if _norm(t) < 1e-5:
                raise ValueError('degenerate')
            t = _unit(t)
            pc = pk - float(var.get('r', 0.03)) * t
            Rg = _frame(a, t, R[:, 0])
            sp.update(qi=qi, s=s, g=g, lead=float(var.get('lead', LEAD[ch])),
                      pg=pc, Rg=Rg, pre=pc - float(var.get('pre', 0.10)) * a,
                      fpre=-1.0, grasp=False, anc=anc, ax=ax, q0k=q,
                      pin=pk + 0.01 * t)
        elif kind in ('grasp', 'push'):
            qi, jid, s = W.cinfo[ch]
            q = float(d.qpos[qi])
            g = W.goal_of(qi)
            sg = 1.0 if g >= q else -1.0
            ps, Rs = W.site_at(s, qi, q)
            ps2, _ = W.site_at(s, qi, q + sg * 0.03)
            v = ps2 - ps
            sp.update(qi=qi, s=s, g=g, lead=float(var.get('lead', LEAD[ch])))
            if kind == 'grasp':
                if ch in ('bottom burner', 'top burner'):
                    a = _unit(np.array(d.xaxis[jid], dtype=float))
                    if a @ (ps - W.base) < 0:
                        a = -a
                else:
                    vh = v.copy()
                    vh[2] = 0.0
                    if _norm(vh) < 1e-6:
                        vh = W.base - ps
                        vh[2] = 0.0
                    a = -_unit(vh)
                h = np.cross(z, a)
                if _norm(h) < 1e-6:
                    h = np.cross(a, [1.0, 0.0, 0.0])
                h = _unit(h)
                vv = np.cross(a, h)
                th = math.radians(float(var.get('th', 0.0)))
                c_hint = math.cos(th) * h + math.sin(th) * vv
                Rg = _frame(a, c_hint, R[:, 0])
                pg = (ps + float(var.get('depth', 0.0)) * a
                      + float(var.get('du', 0.0)) * h + float(var.get('dv', 0.0)) * vv)
                sp.update(pg=pg, Rg=Rg, pre=pg - float(var.get('pre', 0.10)) * a,
                          fpre=1.0, grasp=True)
            else:
                vn = _norm(v)
                vhat = v / vn if vn > 1e-6 else np.array([1.0, 0.0, 0.0])
                a = ps - W.base
                a[2] = 0.0
                a = a - (a @ vhat) * vhat
                a[2] = 0.0
                if _norm(a) < 1e-3:
                    a = ps - W.base
                    a[2] = 0.0
                a = _unit(a)
                Rg = _frame(a, vhat, R[:, 0])
                dz = np.array([0.0, 0.0, float(var.get('dz', 0.0))])
                dep = float(var.get('depth', 0.0))
                pc = ps - float(var.get('r', 0.04)) * vhat + dep * a + dz
                pin = ps + dep * a + dz
                sp.update(pg=pc, Rg=Rg, pre=pc - 0.08 * a, fpre=-1.0, grasp=False,
                          p_rel=Rs.T @ (pin - ps), R_rel=Rs.T @ Rg)
        else:
            lo, hi, hxy = W.kettle_box()
            kpos = d.qpos[23:26].copy()
            mode = var.get('mode', 'site')
            if mode in ('pushd', 'pushf'):
                dxy = KGOAL[:2] - kpos[:2]
                dirv = _unit(np.array([dxy[0], dxy[1], 0.0]))
                cen = 0.5 * (lo + hi)
                rext = 0.5 * (abs(dirv[0]) * (hi[0] - lo[0]) + abs(dirv[1]) * (hi[1] - lo[1]))
                frac = float(var.get('frac', 0.4))
                pc = np.array([cen[0], cen[1], 0.0]) - (rext + 0.025) * dirv
                pc[2] = lo[2] + frac * (hi[2] - lo[2])
                side = np.cross(z, dirv)
                if mode == 'pushd':
                    Rg = _frame(-z, side, R[:, 0])
                    pre = pc + 0.15 * z
                else:
                    Rg = _frame(dirv, side, R[:, 0])
                    pre = pc - 0.12 * dirv
                o = pc - kpos + 0.01 * dirv
                sp.update(pg=pc, Rg=Rg, pre=pre, fpre=-1.0, grasp=False, o=o)
            else:
                a = -z
                if mode == 'site' and W.ksite >= 0:
                    pt = d.site_xpos[W.ksite].copy()
                else:
                    pt = np.array([hxy[0], hxy[1], hi[2] - 0.02])
                cax = [1.0, 0.0, 0.0] if var.get('c', 'x') == 'x' else [0.0, 1.0, 0.0]
                Rg = _frame(a, cax, R[:, 0])
                sp.update(pg=pt, Rg=Rg, pre=pt + 0.12 * z, fpre=1.0, grasp=True)
        return sp

    def end_chore(self, failed=False):
        sp = self.spec
        if failed and self.retry:
            ch = sp['ch']
            if ch not in self.retried and self.t < 300:
                self.retried.add(ch)
                self.plan.append(ch)
        if sp.get('grasp') and self.phase in ('close', 'track', 'carry'):
            self.goto('release')
        else:
            self.enter_retreat()

    def enter_retreat(self):
        p, R = self.W.tool()
        dist = 0.10 if self.spec.get('grasp') else 0.07
        self.spec['ret_p'] = p - dist * R[:, 2]
        self.spec['ret_R'] = R
        self.goto('retreat')

    def progress(self, dist):
        sp = self.spec
        if dist < sp['best'] - 0.005:
            sp['best'] = dist
            sp['imp'] = self.pt
        return (self.pt - sp['imp'] > 22) or (self.pt > 110)

    def _after_retreat(self, depth):
        if self.go_home:
            self.goto('home')
            return self.step_phase(depth + 1)
        self.next_chore()
        if self.phase == 'hold' or depth > 3:
            return None
        return self.step_phase(depth + 1)

    def step_phase(self, depth=0):
        W = self.W
        d = W.d
        p, R = W.tool()
        self.pt += 1
        ph = self.phase
        sp = self.spec
        if ph == 'hold' or (sp is None and ph != 'home'):
            return None
        if ph == 'home':
            q = d.qpos[W.arm_qadr]
            e = W.qnom - q
            if float(np.max(np.abs(e))) < 0.12 or self.pt > 30:
                self.next_chore()
                if self.phase == 'hold' or depth > 3:
                    return None
                return self.step_phase(depth + 1)
            return ('J', np.clip(2.5 * e, -1.0, 1.0), 1.0)
        ch = sp['ch']
        is_done = ch in self.done
        if is_done and ph in ('via', 'pre', 'appr'):
            self.next_chore()
            if self.phase == 'hold' or depth > 3:
                return None
            return self.step_phase(depth + 1)
        if is_done and ph in ('close', 'track', 'carry'):
            self.end_chore()
            ph = self.phase
        if ph == 'via':
            tgt = sp['via']
            if _norm(p - tgt) < 0.08 or self.pt > 25:
                self.goto('pre')
            return tgt, sp['Rg'], 0.8, 2.5, sp['fpre'], False
        if ph == 'pre':
            tgt = sp['pre']
            ang = _norm(_rotvec(sp['Rg'] @ R.T))
            if (_norm(p - tgt) < 0.025 and ang < 0.2) or self.pt > 45:
                self.goto('appr')
            return tgt, sp['Rg'], 0.7, 2.5, sp['fpre'], False
        if ph == 'appr':
            tgt = sp['pg']
            ang = _norm(_rotvec(sp['Rg'] @ R.T))
            if (_norm(p - tgt) < 0.011 and ang < 0.12) or self.pt > 20:
                if sp.get('grasp'):
                    self.goto('close')
                else:
                    self.start_track(p, R)
            return tgt, sp['Rg'], 0.25, 1.5, sp['fpre'], True
        if ph == 'close':
            if self.pt >= 5:
                self.start_track(p, R)
            return sp['pg'], sp['Rg'], 0.2, 1.0, -1.0, True
        if ph == 'track':
            qi = sp['qi']
            q = float(d.qpos[qi])
            g = sp['g']
            qc = q + float(np.clip(g - q, -sp['lead'], sp['lead']))
            if sp['kind'] == 'kpush':
                Rr = _axrot(sp['ax'], qc - sp['q0k'])
                pd = sp['anc'] + Rr @ (sp['pin'] - sp['anc'])
                Rd = Rr @ sp['Rg']
            else:
                ps, Rs = W.site_at(sp['s'], qi, qc)
                pd = ps + Rs @ sp['p_rel']
                Rd = Rs @ sp['R_rel']
            if self.progress(chore_dist(self.qpos, ch)):
                self.end_chore(failed=True)
            return pd, Rd, 0.35, 1.5, -1.0, True
        if ph == 'carry':
            kpos = d.qpos[23:26].copy()
            if sp.get('grasp'):
                wps = sp['wps']
                tgt = wps[sp['wi']] + sp['o']
                if _norm(p - tgt) < 0.03 and sp['wi'] < len(wps) - 1:
                    sp['wi'] += 1
                    tgt = wps[sp['wi']] + sp['o']
                vm = 0.3
            else:
                lead = KGOAL - kpos
                lead[2] = 0.0
                n = _norm(lead)
                if n > 0.06:
                    lead *= 0.06 / n
                tgt = kpos + sp['o'] + lead
                tgt[2] = sp['pg'][2]
                vm = 0.25
            if self.progress(chore_dist(self.qpos, ch)):
                self.end_chore(failed=True)
            return tgt, sp['Rg'], vm, 1.0, -1.0, True
        if ph == 'release':
            if 'hold_p' not in sp or self.pt == 1:
                sp['hold_p'], sp['hold_R'] = p, R
            if self.pt >= 3:
                self.enter_retreat()
            return sp['hold_p'], sp['hold_R'], 0.1, 0.5, 1.0, False
        if ph == 'retreat':
            tgt = sp['ret_p']
            f = 1.0 if sp.get('grasp') else -1.0
            if _norm(p - tgt) < 0.03 or self.pt > 12:
                return self._after_retreat(depth)
            return tgt, sp['ret_R'], 0.5, 1.5, f, False
        return None

    def start_track(self, p, R):
        sp = self.spec
        W = self.W
        sp['best'] = 1e9
        sp['imp'] = 0
        if sp['kind'] == 'kettle':
            kpos = W.d.qpos[23:26].copy()
            if sp.get('grasp'):
                sp['o'] = p - kpos
                sp['wps'] = [kpos + np.array([0.0, 0.0, 0.08]),
                             KGOAL + np.array([0.0, 0.0, 0.08])]
                sp['wi'] = 0
            self.goto('carry')
            return
        if sp.get('grasp'):
            q = float(W.d.qpos[sp['qi']])
            ps, Rs = W.site_at(sp['s'], sp['qi'], q)
            sp['p_rel'] = Rs.T @ (p - ps)
            sp['R_rel'] = Rs.T @ R
        self.goto('track')

    def act(self, obs, plan):
        W = self.W
        if isinstance(obs, dict):
            o = np.asarray(obs['observation'], dtype=float)
        else:
            o = np.asarray(obs, dtype=float)
        q = o[0:9]
        qv = o[9:18]
        if self.qf is None or self.exact:
            self.qf = q.copy()
        else:
            self.qf = 0.5 * q + 0.5 * (self.qf + DT * qv)
        qpos = np.array(W.q0, dtype=float).copy()
        qpos[:9] = self.qf
        n = min(21, W.nq - 9)
        qpos[9:9 + n] = o[18:18 + n]
        W.set_state(qpos)
        self.qpos = qpos
        self.t += 1
        if self.plan is None:
            self.start(list(plan))
        for c in self.plan:
            if c not in self.done and chore_dist(qpos, c) < DONE_TOL:
                self.done.add(c)
        cmd = self.step_phase()
        if cmd is None:
            return [0.0] * 9
        if isinstance(cmd[0], str):
            dq, f = cmd[1], cmd[2]
            return [float(x) for x in dq] + [float(f), float(f)]
        pd, Rd, vm, wm, f, use_int = cmd
        p, R = W.tool()
        dq = W.ik(p, R, pd, Rd, vm, wm, self.integ, use_int)
        return [float(x) for x in dq] + [float(f), float(f)]


# ---------------- module-level ----------------
_W = None


def _init():
    global _W
    if _W is None:
        _W = World()


try:
    _init()
except Exception:
    _W = None

_STSPEC = None


def _getstate(u):
    global _STSPEC
    m, d = u.model, u.data
    try:
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        n = mujoco.mj_stateSize(m, spec)
        s = np.empty(n)
        mujoco.mj_getState(m, d, s, spec)
        _STSPEC = spec
        return ('s', s)
    except Exception:
        return ('c', dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(),
                          ctrl=d.ctrl.copy(), warm=d.qacc_warmstart.copy(), time=d.time,
                          qfa=d.qfrc_applied.copy(), xfa=d.xfrc_applied.copy(),
                          mp=d.mocap_pos.copy(), mq=d.mocap_quat.copy()))


def _setstate(u, st):
    m, d = u.model, u.data
    if st[0] == 's':
        mujoco.mj_setState(m, d, st[1], _STSPEC)
    else:
        c = st[1]
        d.qpos[:] = c['qpos']
        d.qvel[:] = c['qvel']
        d.act[:] = c['act']
        d.ctrl[:] = c['ctrl']
        d.qacc_warmstart[:] = c['warm']
        d.time = c['time']
        d.qfrc_applied[:] = c['qfa']
        d.xfrc_applied[:] = c['xfa']
        d.mocap_pos[:] = c['mp']
        d.mocap_quat[:] = c['mq']
    mujoco.mj_forward(m, d)


def _obs(u):
    q = np.array(u.data.qpos, dtype=float)
    v = np.array(u.data.qvel, dtype=float)
    return {'observation': np.concatenate([q[:9], v[:9], q[9:30], v[9:29]])}


def _step_sim(a):
    if _W.use_wrapped:
        _W.env.step(np.asarray(a, dtype=np.float32))
    else:
        _W.env.unwrapped.step(np.asarray(a, dtype=np.float64))


class _Node:
    def __init__(self, parent, acts, qrec, steps, snap, done, key):
        self.parent = parent
        self.acts = acts
        self.qrec = qrec
        self.steps = steps
        self.snap = snap
        self.done = done
        self.key = key


def _attempt(ch, var, node, last):
    u = _W.env.unwrapped
    maxs = min(CAP[ch] + (0 if last else 35), MAXT - node.steps)
    if maxs < 30:
        return None, 1e9
    _setstate(u, node.snap)
    ctrl = Controller(_W, {ch: var}, retry=False, exact=True, go_home=not last)
    acts, qrec = [], []
    succ = False
    mind = 1e9
    for k in range(maxs):
        qp = u.data.qpos
        dd = chore_dist(qp, ch)
        mind = min(mind, dd)
        if dd < DONE_TOL and not succ:
            succ = True
            ctrl.done.add(ch)
        if succ and (last or ctrl.phase == 'hold'):
            break
        if (not succ) and ctrl.phase == 'hold':
            break
        qrec.append(np.array(qp[:7], dtype=float))
        try:
            a = ctrl.act(_obs(u), [ch])
        except Exception:
            a = [0.0] * 9
        a32 = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0).astype(np.float32)
        acts.append(a32)
        _step_sim(a32)
    if not succ and chore_dist(u.data.qpos, ch) < DONE_TOL:
        succ = True
    if not succ:
        return None, mind
    child = _Node(node, acts, qrec, node.steps + len(acts), _getstate(u),
                  node.done + (ch,), None)
    return child, len(acts)


_CACHE = {}


def _try_chore(node, ch, last, deadline):
    key = (node.key, ch, last)
    if key in _CACHE:
        return _CACHE[key]
    vl = list(_VRANK[ch])
    vl = vl[:4] if _ASUCC[ch] else vl[:1]
    res = None
    truncated = False
    for vi in vl:
        if time.time() > deadline:
            truncated = True
            break
        child, _ = _attempt(ch, VARIANTS[ch][vi], node, last)
        if child is not None:
            child.key = node.key + ((ch, vi),)
            res = child
            break
    if res is not None or not truncated:
        _CACHE[key] = res
    return res


def _assemble(node):
    segs = []
    n = node
    while n is not None and n.parent is not None:
        segs.append(n)
        n = n.parent
    segs.reverse()
    acts, qrec = [], []
    for s in segs:
        acts += s.acts
        qrec += s.qrec
    if acts:
        A = np.array(acts, dtype=np.float32)
        Q = np.array(qrec, dtype=float)
    else:
        A = np.zeros((0, 9), dtype=np.float32)
        Q = np.zeros((0, 7))
    return {'acts': A, 'qrec': Q, 'done': set(node.done)}


def _prio(c):
    return (0 if _ASUCC[c] else 1, _STEPS[c], RANK.index(c))


def _build(combo, root, deadline):
    rem = sorted(combo, key=_prio)
    node = root
    while rem:
        if time.time() > deadline:
            break
        got = False
        for ch in list(rem):
            last = len(rem) == 1
            r = _try_chore(node, ch, last, deadline)
            if r is not None:
                node = r
                rem.remove(ch)
                got = True
                break
        if not got:
            break
    return node


def _rand_var(ch, rng, base=None):
    if base is not None and rng.random() < 0.5:
        v = dict(base)
        for k, sc in (('th', 20.0), ('depth', 0.008), ('du', 0.008), ('dv', 0.008),
                      ('lead', 0.08), ('r', 0.01), ('dz', 0.01), ('frac', 0.08),
                      ('phi', 25.0), ('rr', 0.006), ('pre', 0.02)):
            if k in v:
                v[k] = float(v[k]) + float(rng.normal()) * sc
        if 'lead' in v:
            v['lead'] = max(0.03, v['lead'])
        if 'r' in v:
            v['r'] = max(0.01, v['r'])
        return v
    U = lambda a, b: float(rng.uniform(a, b))
    if ch in ('bottom burner', 'top burner'):
        if rng.random() < 0.5:
            return {'th': U(-90, 90), 'depth': U(-0.005, 0.035), 'du': U(-0.012, 0.012),
                    'dv': U(-0.012, 0.012), 'lead': U(0.25, 0.7)}
        return {'kind': 'kpush', 'phi': U(0, 360), 'rr': U(0.008, 0.035),
                'depth': U(-0.035, 0.01), 'r': U(0.015, 0.05), 'lead': U(0.2, 0.6)}
    if ch in ('hinge cabinet', 'microwave'):
        th = U(-25, 25) if rng.random() < 0.6 else U(65, 115)
        return {'th': th, 'depth': U(-0.015, 0.04), 'du': U(-0.02, 0.02),
                'dv': U(-0.02, 0.02), 'lead': U(0.1, 0.5), 'pre': U(0.07, 0.14)}
    if ch in ('light switch', 'slide cabinet'):
        return {'r': U(0.02, 0.09), 'depth': U(-0.02, 0.04), 'dz': U(-0.03, 0.03),
                'lead': LEAD[ch] * U(0.5, 1.8)}
    mode = ['pushf', 'pushd', 'site', 'top'][int(rng.integers(0, 4))]
    if mode in ('pushf', 'pushd'):
        return {'mode': mode, 'frac': U(0.15, 0.6)}
    return {'mode': mode, 'c': 'x' if rng.random() < 0.5 else 'y'}


def _calibrate(budget=228.0):
    t0 = time.time()
    tend = t0 + budget
    u = _W.env.unwrapped
    try:
        _W.env.reset(seed=0)
    except Exception:
        u.reset(seed=0)
    root = _Node(None, [], [], 0, _getstate(u), (), ())
    rng = np.random.default_rng(12345)

    # Phase A: per-chore variant ranking from the start state.
    succ = {c: [] for c in CHORES}
    fail = {c: [] for c in CHORES}
    for ch in CHORES:
        tch = time.time() + 11.0
        for vi, var in enumerate(VARIANTS[ch]):
            if time.time() > tch:
                break
            try:
                child, sc = _attempt(ch, var, root, False)
            except Exception:
                child, sc = None, 1e9
            if child is not None:
                succ[ch].append((sc, vi))
                if len(succ[ch]) >= 2:
                    break
            else:
                fail[ch].append((sc, vi))
    tA = t0 + 100.0
    while time.time() < tA:
        uns = [c for c in CHORES if not succ[c]]
        if not uns:
            break
        for ch in uns:
            if time.time() > tA:
                break
            base = None
            if fail[ch]:
                base = VARIANTS[ch][min(fail[ch])[1]]
            var = _rand_var(ch, rng, base)
            VARIANTS[ch].append(var)
            vi = len(VARIANTS[ch]) - 1
            try:
                child, sc = _attempt(ch, var, root, False)
            except Exception:
                child, sc = None, 1e9
            if child is not None:
                succ[ch].append((sc, vi))
            else:
                fail[ch].append((sc, vi))
    for ch in CHORES:
        s = sorted(succ[ch])
        f = sorted(fail[ch])
        tried = set(v for _, v in s + f)
        rank = [v for _, v in s] + [v for _, v in f] + \
            [v for v in range(len(VARIANTS[ch])) if v not in tried]
        _VRANK[ch] = rank
        _ASUCC[ch] = len(s) > 0
        _STEPS[ch] = s[0][0] if s else 999
        _PARAMS[ch] = dict(VARIANTS[ch][rank[0]])

    # Phase B: chain search per 4-chore set.
    combos = list(itertools.combinations(CHORES, 4))
    combos.sort(key=lambda cb: tuple(sorted(_prio(c) for c in cb)))
    for i, combo in enumerate(combos):
        now = time.time()
        left = len(combos) - i
        rem_t = tend - now
        if rem_t <= 0:
            break
        dl = min(tend, now + 1.8 * rem_t / left)
        try:
            node = _build(combo, root, dl)
        except Exception:
            continue
        if node.parent is not None:
            _PLANS[frozenset(combo)] = _assemble(node)
    # second pass for unfinished combos with leftover time
    for combo in combos:
        if time.time() > tend:
            break
        k = frozenset(combo)
        if k in _PLANS and len(_PLANS[k]['done']) == 4:
            continue
        try:
            node = _build(combo, root, tend)
        except Exception:
            continue
        if node.parent is not None:
            old = _PLANS.get(k)
            if old is None or len(node.done) > len(old['done']):
                _PLANS[k] = _assemble(node)


def setup(llm=None):
    try:
        _init()
    except Exception:
        return
    try:
        _calibrate()
    except Exception:
        pass
    _CACHE.clear()
    try:
        _W.env.unwrapped.reset(seed=0)
    except Exception:
        pass
    reset()
    gc.collect()
    try:
        gc.freeze()
    except Exception:
        pass


class _Runner:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t = 0
        self.plan = None
        self.key = None
        self.goal = []
        self.ef = np.zeros(7)
        self.live = None
        self.rem = None

    def act(self, obs):
        if isinstance(obs, dict):
            o = np.asarray(obs['observation'], dtype=float)
            goal = obs.get('goal', ())
        else:
            o = np.asarray(obs, dtype=float)
            goal = ()
        if self.key is None:
            names = []
            try:
                for g in goal:
                    g = str(g)
                    if g in CHORE_IDX and g not in names:
                        names.append(g)
            except Exception:
                pass
            self.goal = names
            self.key = frozenset(names)
            self.plan = _PLANS.get(self.key)
        t = self.t
        self.t += 1
        pl = self.plan
        if pl is not None and t < len(pl['acts']):
            a = pl['acts'][t].astype(np.float64)
            e = pl['qrec'][t] - o[:7]
            self.ef = 0.6 * self.ef + 0.4 * e
            corr = _FB['k'] * np.sign(self.ef) * np.maximum(np.abs(self.ef) - _FB['dz'], 0.0)
            if np.any(corr != 0.0):
                a = a.copy()
                a[:7] = np.clip(a[:7] + corr, -1.0, 1.0)
            return [float(x) for x in a]
        if _W is None:
            return [0.0] * 9
        if self.live is None:
            done = pl['done'] if pl is not None else set()
            self.rem = sorted([c for c in self.goal if c not in done], key=_prio)
            self.live = Controller(_W, _PARAMS, retry=True, exact=False, go_home=True)
        if not self.rem:
            return [0.0] * 9
        return self.live.act(obs, self.rem)


_RUN = _Runner()


def reset():
    _RUN.reset()


def act(obs):
    try:
        a = _RUN.act(obs)
        return [float(np.clip(x, -1.0, 1.0)) for x in a]
    except Exception:
        return [0.0] * 9
