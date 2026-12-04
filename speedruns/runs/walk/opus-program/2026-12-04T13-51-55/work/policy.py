"""Hopper-v5 walk policy: linear state-feedback trained with Augmented Random Search (ARS-V2).

The weights are cached in ars_hopper_weights.npz next to this file.
If that file is missing, setup() trains the policy (about 5-25 min, single process)
and saves it. To pre-train offline, run: python policy.py

act() is one 3x11 matrix-vector product, which takes microseconds,
so the 0.008 s real-time budget is never exceeded.
"""
import os
import time

import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_WFILE = os.path.join(_DIR, "ars_hopper_weights.npz")

OBS_DIM = 11
ACT_DIM = 3
HORIZON = 1000
DT = 0.008
V_CAP = 0.8          # forward-speed reward cap: rewards a steady gait over a fast, risky one
TIME_BUDGET = 25 * 60  # seconds allowed for training

_W = None
_mu = None
_sd = None


# ---------------------------------------------------------------------------
# Training (ARS V2-t: observation normalisation + top-b directions)
# ---------------------------------------------------------------------------

def _make_raw_env():
    try:
        from task_env import make_env
        env = make_env()
    except Exception:
        import gymnasium
        env = gymnasium.make("Hopper-v5")
    return env.unwrapped


def _rollout(env, W, mu, sd, seed, states=None):
    obs, _ = env.reset(seed=int(seed))
    x0 = float(env.data.qpos[0])
    fit = 0.0
    steps = 0
    for _ in range(HORIZON):
        a = np.clip(W @ ((obs - mu) / sd), -1.0, 1.0)
        xb = float(env.data.qpos[0])
        obs, _, term, _, _ = env.step(a)
        xa = float(env.data.qpos[0])
        v = (xa - xb) / DT
        fit += 1.0 + min(max(v, -1.0), V_CAP)
        steps += 1
        if states is not None:
            states.append(obs)
        if term:
            break
    dx = float(env.data.qpos[0]) - x0
    success = steps == HORIZON and dx >= 2.0
    return fit, success


def _evaluate(env, W, mu, sd, seeds):
    succ = 0
    fits = []
    for s in seeds:
        f, ok = _rollout(env, W, mu, sd, s)
        fits.append(f)
        succ += int(ok)
    return succ, float(np.mean(fits))


def train(time_budget=TIME_BUDGET, verbose=False):
    env = _make_raw_env()
    rng = np.random.default_rng(12345)

    N, B = 8, 4          # directions per iteration, top directions kept
    STEP = 0.02
    NOISE = 0.025

    W = np.zeros((ACT_DIM, OBS_DIM))
    # Running observation statistics.
    n = 0
    mean = np.zeros(OBS_DIM)
    m2 = np.zeros(OBS_DIM)
    mu = np.zeros(OBS_DIM)
    sd = np.ones(OBS_DIM)

    eval_seeds = list(range(900, 920))
    confirm_seeds = list(range(900, 960))
    best = (-1.0, W.copy(), mu.copy(), sd.copy())

    t0 = time.time()
    it = 0
    while time.time() - t0 < time_budget:
        it += 1
        deltas = rng.standard_normal((N, ACT_DIM, OBS_DIM))
        rp = np.zeros(N)
        rm = np.zeros(N)
        states = []
        for k in range(N):
            seed = int(rng.integers(0, 900))
            rp[k], _ = _rollout(env, W + NOISE * deltas[k], mu, sd, seed, states)
            rm[k], _ = _rollout(env, W - NOISE * deltas[k], mu, sd, seed, states)

        order = np.argsort(-np.maximum(rp, rm))[:B]
        sel = np.concatenate([rp[order], rm[order]])
        sig = sel.std()
        if sig < 1e-6:
            sig = 1.0
        grad = np.zeros_like(W)
        for k in order:
            grad += (rp[k] - rm[k]) * deltas[k]
        W = W + STEP / (B * sig) * grad

        # Update normalisation statistics (Chan parallel update).
        S = np.asarray(states)
        if len(S):
            bn = S.shape[0]
            bmean = S.mean(axis=0)
            bm2 = ((S - bmean) ** 2).sum(axis=0)
            tot = n + bn
            d = bmean - mean
            mean = mean + d * bn / tot
            m2 = m2 + bm2 + d * d * n * bn / tot
            n = tot
            mu = mean.copy()
            sd = np.maximum(np.sqrt(m2 / max(n - 1, 1)), 1e-2)

        if it % 10 == 0:
            succ, mf = _evaluate(env, W, mu, sd, eval_seeds)
            score = succ * 10000.0 + mf
            if verbose:
                print(f"it {it} t {time.time() - t0:.0f}s succ {succ}/20 fit {mf:.0f} "
                      f"train max {max(rp.max(), rm.max()):.0f}", flush=True)
            if score > best[0]:
                best = (score, W.copy(), mu.copy(), sd.copy())
            if succ == len(eval_seeds):
                c, _ = _evaluate(env, W, mu, sd, confirm_seeds)
                if verbose:
                    print(f"  confirm {c}/{len(confirm_seeds)}", flush=True)
                if c >= len(confirm_seeds) - 1:
                    best = (1e9, W.copy(), mu.copy(), sd.copy())
                    break

    _, Wb, mub, sdb = best
    try:
        np.savez(_WFILE, W=Wb, mu=mub, sd=sdb)
    except Exception:
        pass
    return Wb, mub, sdb


# ---------------------------------------------------------------------------
# Policy interface
# ---------------------------------------------------------------------------

def _ensure():
    global _W, _mu, _sd
    if _W is not None:
        return
    if os.path.exists(_WFILE):
        try:
            d = np.load(_WFILE)
            _W, _mu, _sd = d["W"], d["mu"], d["sd"]
            return
        except Exception:
            pass
    _W, _mu, _sd = train()


def setup(llm=None):
    _ensure()


def reset():
    _ensure()


def act(obs):
    if _W is None:
        _ensure()
    o = np.asarray(obs, dtype=np.float64)
    a = np.clip(_W @ ((o - _mu) / _sd), -1.0, 1.0)
    return [float(a[0]), float(a[1]), float(a[2])]


if __name__ == "__main__":
    W, mu, sd = train(verbose=True)
    _W, _mu, _sd = W, mu, sd
    env = _make_raw_env()
    succ, mf = _evaluate(env, W, mu, sd, list(range(0, 100)))
    print(f"seeds 0-99: success {succ}/100, mean fitness {mf:.0f}")
