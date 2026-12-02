"""Behaviour cloning on Push with a small numpy MLP (no torch).

Expert = the scripted push policy. While recording demos, Gaussian noise is added to the
executed action (std = `noise` x max speed) but the label is the clean expert action, so
the data also shows how to recover from small mistakes.

MLP: 10 inputs -> 64 -> 64 -> 2 (tanh), output = action / max_speed. 4,994 parameters.
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from envs import make  # noqa: E402
from harnesses.base import run_episode  # noqa: E402
from harnesses.scripted import push_policy  # noqa: E402

VMAX = 0.02
DEMO_SEED_BASE = 10_000  # demo seeds never overlap the evaluation seeds 0..49


def features(obs):
    r = np.array([obs["robot_x"], obs["robot_y"]])
    b = np.array([obs["block_x"], obs["block_y"]])
    g = np.array([obs["goal_x"], obs["goal_y"]])
    return np.concatenate([r, b, g, (b - r) * 4.0, (g - b) * 2.0])


def collect_demos(n, noise=0.3, seed_base=DEMO_SEED_BASE, rng_seed=0):
    env = make("push")
    rng = np.random.default_rng(rng_seed)
    X, Y = [], []
    for i in range(n):
        obs = env.reset(seed_base + i)
        done = False
        while not done:
            a = np.array(push_policy(obs))
            X.append(features(obs))
            Y.append(a / VMAX)
            obs, done, _ = env.step(a + rng.normal(0.0, noise * VMAX, size=2))
    return np.array(X), np.array(Y)


class MLP:
    def __init__(self, n_in=10, hidden=64, n_out=2, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)), "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)), "b2": np.zeros(hidden),
            "W3": rng.normal(0, 1 / np.sqrt(hidden), (hidden, n_out)), "b3": np.zeros(n_out),
        }

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, X):
        p = self.p
        h1 = np.tanh(X @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        return h2 @ p["W3"] + p["b3"], (h1, h2)

    def fit(self, X, Y, steps=3000, batch=256, lr=2e-3, seed=0):
        """Adam on mean squared error."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(w) for k, w in self.p.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        p = self.p
        for t in range(1, steps + 1):
            idx = rng.integers(0, len(X), size=min(batch, len(X)))
            x, y = X[idx], Y[idx]
            out, (h1, h2) = self.forward(x)
            g_out = 2 * (out - y) / len(x)
            g = {"W3": h2.T @ g_out, "b3": g_out.sum(0)}
            d2 = (g_out @ p["W3"].T) * (1 - h2 ** 2)
            g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
            d1 = (d2 @ p["W2"].T) * (1 - h1 ** 2)
            g["W1"], g["b1"] = x.T @ d1, d1.sum(0)
            for k in p:
                m[k] = b1 * m[k] + (1 - b1) * g[k]
                v[k] = b2 * v[k] + (1 - b2) * g[k] ** 2
                mh = m[k] / (1 - b1 ** t)
                vh = v[k] / (1 - b2 ** t)
                p[k] -= lr * mh / (np.sqrt(vh) + eps)
        out, _ = self.forward(X)
        return float(np.mean((out - Y) ** 2))

    def policy(self, obs):
        out, _ = self.forward(features(obs)[None])
        return tuple(out[0] * VMAX)


def train_and_eval(n_demos, eval_seeds, noise=0.3, steps=3000):
    # numpy on macOS Accelerate can raise spurious "divide by zero in matmul" flags on finite
    # inputs; silence them and check the trained weights are finite instead.
    with np.errstate(all="ignore"):
        return _train_and_eval(n_demos, eval_seeds, noise, steps)


def _train_and_eval(n_demos, eval_seeds, noise, steps):
    t0 = time.perf_counter()
    X, Y = collect_demos(n_demos, noise=noise)
    net = MLP()
    mse = net.fit(X, Y, steps=steps)
    if not all(np.all(np.isfinite(v)) for v in net.p.values()) or not np.isfinite(mse):
        raise FloatingPointError("training diverged (non-finite weights)")
    train_s = time.perf_counter() - t0
    env = make("push")
    t1 = time.perf_counter()
    outs = [run_episode(env, s, net.policy) for s in eval_seeds]
    return {
        "method": "behaviour_cloning", "n_demos": n_demos, "samples": len(X),
        "params": net.n_params(), "train_mse": round(mse, 5),
        "success": sum(o["success"] for o in outs) / len(outs),
        "score": sum(o["score"] for o in outs) / len(outs),
        "train_s": round(train_s, 2), "eval_s": round(time.perf_counter() - t1, 2),
        "episodes": len(outs),
    }


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(train_and_eval(n, list(range(50))))
