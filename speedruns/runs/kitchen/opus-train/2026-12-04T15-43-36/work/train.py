import os, time, numpy as np, mujoco, torch, torch.nn as nn
from task_env import make_env

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))

_SHARED = r'''
import numpy as np
CH = ['microwave','kettle','bottom burner','top burner','light switch','slide cabinet','hinge cabinet']
GOALS = {'bottom burner':([11,12],[-0.88,-0.01]),'top burner':([15,16],[-0.92,-0.01]),
 'light switch':([17,18],[-0.69,-0.05]),'slide cabinet':([19],[0.37]),'hinge cabinet':([20,21],[0.0,1.45]),
 'microwave':([22],[-0.75]),'kettle':([23,24,25,26,27,28,29],[-0.23,0.75,1.62,0.99,0.0,0.0,-0.06])}
TMAX = 130
class Seq:
    def reset(self, goal):
        self.goal = list(goal); self.done = set(); self.skip = set(); self.cur = None; self.t = 0
    def update(self, qpos_of):
        for c in self.goal:
            idx, g = GOALS[c]
            if np.linalg.norm(np.array([qpos_of(i) for i in idx]) - np.array(g)) < 0.3: self.done.add(c)
        if self.cur is None or self.cur in self.done or self.t > TMAX:
            if self.cur is not None and self.cur not in self.done and self.t > TMAX: self.skip.add(self.cur)
            cand = [c for c in CH if c in self.goal and c not in self.done]
            if cand:
                pref = [c for c in cand if c not in self.skip]
                if not pref: self.skip.clear(); pref = cand
                self.cur = pref[0]
            self.t = 0
        self.t += 1
        return self.cur, self.t
def feats(o, goal, cur, t):
    gm = np.array([1.0 if c in goal else 0.0 for c in CH])
    oh = np.array([1.0 if c == cur else 0.0 for c in CH])
    return np.concatenate([np.asarray(o, dtype=np.float64), gm, oh, [t / 100.0]]).astype(np.float32)
'''
exec(_SHARED)

POLICY = _SHARED + r'''
import os
_W = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'policy_weights.npz'))
_L = [(_W['W%d' % i], _W['b%d' % i]) for i in range(4)]
_seq = Seq(); _started = [False]
def reset():
    _started[0] = False
def act(obs):
    o = np.asarray(obs['observation']); goal = tuple(obs['goal'])
    if not _started[0]:
        _seq.reset(goal); _started[0] = True
    cur, t = _seq.update(lambda i: o[i + 9])
    x = (feats(o, goal, cur, t) - _W['mu']) / _W['sd']
    for k, (W, b) in enumerate(_L):
        x = x @ W + b
        if k < 3: x = np.maximum(x, 0)
    return np.clip(x, -1, 1).tolist()
'''

class Expert:
    def __init__(self, env):
        self.m = env.unwrapped.model; self.d = env.unwrapped.data; m = self.m
        self.ee = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'end_effector')
        self.kb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'kettle')
        self.ks = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'kettle_site')
        sites = {'bottom burner': ['knob%d_site' % i for i in range(1, 5)], 'top burner': ['knob%d_site' % i for i in range(1, 5)],
                 'light switch': ['light_site'], 'slide cabinet': ['slide_site'], 'hinge cabinet': ['hinge_site1', 'hinge_site2'],
                 'microwave': ['microhandle_site']}
        self.info = {}
        for c, names in sites.items():
            qi = GOALS[c][0][0] if c != 'hinge cabinet' else 21
            j = [k for k in range(m.njnt) if m.jnt_qposadr[k] == qi][0]
            b = m.jnt_bodyid[j]
            sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in names]
            def under(sb):
                while sb > 0:
                    if sb == b: return True
                    sb = m.body_parentid[sb]
                return False
            good = [s for s in sids if under(m.site_bodyid[s])]
            self.info[c] = dict(j=j, qi=qi, b=b, dof=m.jnt_dofadr[j], g=GOALS[c][1][GOALS[c][0].index(qi)],
                                sites=good if good else sids)
    def reset(self):
        self.Rt = self.d.site_xmat[self.ee].reshape(3, 3).copy()
        self.q0 = self.d.qpos[:7].copy(); self.cur = None
    def _dir(self, c, p):
        I = self.info[c]; jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, p, I['b'])
        col = jp[:, I['dof']] * np.sign(I['g'] - self.d.qpos[I['qi']] + 1e-9)
        n = np.linalg.norm(col)
        return col / n if n > 1e-6 else np.array([0, -1.0, 0])
    def _start(self, c):
        self.cur = c; self.ph = 0; self.pt = 0
        if c == 'kettle':
            self.app = np.array([0, 0, 0.15]); return
        I = self.info[c]; d = self.d; b = I['b']
        bp, R = d.xpos[b], d.xmat[b].reshape(3, 3)
        if len(I['sites']) > 1:
            s = max(I['sites'], key=lambda s: np.linalg.norm(d.site_xpos[s] - bp))
        else:
            s = min(I['sites'], key=lambda s: np.linalg.norm(d.site_xpos[s] - bp))
        p = d.site_xpos[s].copy()
        if 'burner' in c:
            a = d.xaxis[I['j']]; u = np.cross(a, [0, 0, 1.0]); u /= np.linalg.norm(u) + 1e-9
            best = None
            for sg in (1, -1):
                pc = p + sg * 0.03 * u; dz = self._dir(c, pc)[2]
                if best is None or dz < best[0]: best = (dz, pc)
            p = best[1]; self.app = np.array([0, 0, 0.12])
        elif c in ('light switch', 'slide cabinet'):
            self.app = np.array([0, -0.12, 0])
        else:
            self.app = np.array([0, 0, 0.12])
        self.loc = R.T @ (p - bp)
    def _contact(self):
        c = self.cur; d = self.d
        if c == 'kettle':
            ctr = d.xpos[self.kb].copy(); dd = np.array([-0.23 - ctr[0], 0.75 - ctr[1], 0.0])
            dd /= np.linalg.norm(dd) + 1e-9
            return ctr - dd * 0.09 + np.array([0, 0, 0.07]), dd
        I = self.info[c]; b = I['b']
        p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.loc
        return p, self._dir(c, p)
    def act(self, cur):
        if cur != self.cur: self._start(cur)
        p, dd = self._contact(); ee = self.d.site_xpos[self.ee].copy()
        pre = p - dd * 0.05; via = pre + self.app
        self.pt += 1
        if self.ph == 0:
            tgt = via
            if np.linalg.norm(ee - via) < 0.04 or self.pt > 60: self.ph, self.pt = 1, 0
        elif self.ph == 1:
            tgt = pre
            if np.linalg.norm(ee - pre) < 0.025 or self.pt > 40: self.ph, self.pt = 2, 0
        else:
            tgt = p + dd * 0.05
            if np.linalg.norm(ee - p) > 0.12: self.ph, self.pt = 0, 0
        return self._ik(ee, tgt)
    def _ik(self, ee, tgt):
        m, d = self.m, self.d
        v = 6.0 * (tgt - ee); n = np.linalg.norm(v)
        if n > 0.4: v *= 0.4 / n
        R = d.site_xmat[self.ee].reshape(3, 3)
        w = 2.0 * 0.5 * sum(np.cross(R[:, i], self.Rt[:, i]) for i in range(3))
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.ee)
        J = np.vstack([jp[:, :7], jr[:, :7]])
        Jp = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
        dq = Jp @ np.concatenate([v, w])
        dq += (np.eye(7) - Jp @ J) @ (0.5 * (self.q0 - d.qpos[:7]))
        return np.concatenate([np.clip(dq, -1, 1), [-1.0, -1.0]])

env = make_env(); ex = Expert(env); seq = Seq()
X, Y = [], []; seed = 0; succ = 0; prog = []
while time.time() - T0 < 170 and seed < 1000:
    obs, _ = env.reset(seed=seed); goal = tuple(obs['goal'])
    ex.reset(); seq.reset(goal); noise = np.random.uniform(0, 0.3) if seed % 4 else 0.0
    qp = env.unwrapped.data.qpos
    for t in range(400):
        o = np.asarray(obs['observation'])
        cur, ct = seq.update(lambda i: qp[i])
        a = ex.act(cur)
        X.append(feats(o, goal, cur, ct)); Y.append(a.astype(np.float32))
        ae = np.clip(a + noise * np.random.randn(9), -1, 1)
        obs, r, term, trunc, info = env.step(ae)
        if term or trunc: break
    seq.update(lambda i: qp[i])
    prog.append(len(seq.done) / 4); succ += len(seq.done) == 4
    seed += 1
    if seed % 10 == 0:
        print(f'[{time.time()-T0:.0f}s] eps {seed} samples {len(X)} expert succ {succ}/{seed} prog {np.mean(prog):.2f}', flush=True)

X = np.array(X); Y = np.array(Y)
mu = X.mean(0); sd = X.std(0) + 1e-3
Xt = torch.tensor((X - mu) / sd); Yt = torch.tensor(Y)
net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                    nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 9))
opt = torch.optim.Adam(net.parameters(), 1e-3); ep = 0
while time.time() - T0 < 265:
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 512):
        idx = perm[i:i + 512]
        loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    ep += 1
    print(f'[{time.time()-T0:.0f}s] epoch {ep} loss {loss.item():.4f}', flush=True)

lin = [l for l in net if isinstance(l, nn.Linear)]
W = {'mu': mu.astype(np.float32), 'sd': sd.astype(np.float32)}
for i, l in enumerate(lin):
    W['W%d' % i] = l.weight.detach().numpy().T.copy(); W['b%d' % i] = l.bias.detach().numpy().copy()
np.savez(os.path.join(HERE, 'policy_weights.npz'), **W)
with open(os.path.join(HERE, 'policy.py'), 'w') as f:
    f.write(POLICY)
print(f'[{time.time()-T0:.0f}s] wrote policy.py and policy_weights.npz', flush=True)
