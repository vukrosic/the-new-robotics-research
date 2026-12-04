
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
