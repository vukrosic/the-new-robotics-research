import os, numpy as np
_d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_weights.npz"))
_W, _m, _s = _d["W"], _d["mean"], _d["std"]

def reset():
    pass

def act(obs):
    o = (np.asarray(obs, dtype=np.float64) - _m) / _s
    return np.clip(_W @ o, -1.0, 1.0).tolist()
