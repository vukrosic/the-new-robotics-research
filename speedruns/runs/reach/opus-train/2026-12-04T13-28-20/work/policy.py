import os
import numpy as np

_W = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_weights.npz"))
_MU = _W["mu"].astype(np.float32)
_SD = _W["sd"].astype(np.float32)
_L = [(_W[f"net_{i}_weight"].T.copy(), _W[f"net_{i}_bias"].copy()) for i in (0, 2, 4, 6)]


def reset():
    pass


def act(obs):
    h = (np.asarray(obs, dtype=np.float32) - _MU) / _SD
    for j, (w, b) in enumerate(_L):
        h = h @ w + b
        if j < 3:
            h = h / (1.0 + np.exp(-h))
    h = np.clip(h, -1.0, 1.0)
    return [float(h[0]), float(h[1])]
