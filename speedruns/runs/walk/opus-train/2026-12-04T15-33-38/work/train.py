# train.py - ARS (Mania et al. 2018, V2-t) on a linear neural policy (single dense layer) for Hopper-v5.
import os, time, numpy as np, multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
BUDGET = 255.0
OBS, ACT = 11, 3
N_DIR, TOP_B, STEP, NOISE = 16, 8, 0.02, 0.03

_env = None
def _get_env():
    global _env
    if _env is None:
        import sys; sys.path.insert(0, HERE)
        from task_env import make_env
        _env = make_env()
    return _env

def rollout(args):
    M, mean, std, seed, shift = args
    env = _get_env()
    obs, _ = env.reset(seed=int(seed))
    x0 = None
    tot, n = 0.0, 0
    s1 = np.zeros(OBS); s2 = np.zeros(OBS)
    alive = True
    for t in range(1000):
        s1 += obs; s2 += obs * obs; n += 1
        a = np.clip(M @ ((obs - mean) / std), -1, 1)
        obs, r, term, trunc, info = env.step(a)
        if x0 is None:
            x0 = info["x_position"] - info.get("x_velocity", 0) * 0.008
        tot += r - shift
        if term:
            alive = False; break
        if trunc: break
    x = info["x_position"]
    succ = alive and t == 999 and (x - x0) >= 2.0
    return tot, s1, s2, n, succ

def main():
    pool = mp.Pool(min(10, os.cpu_count() or 4))
    rng = np.random.default_rng(0)
    M = np.zeros((ACT, OBS))
    mean = np.zeros(OBS); std = np.ones(OBS)
    S1 = np.zeros(OBS); S2 = np.zeros(OBS); CNT = 0
    best = (-1, -1e9, M.copy(), mean.copy(), std.copy())
    seed_ctr = 0; it = 0
    while time.time() - T0 < BUDGET:
        it += 1
        deltas = rng.standard_normal((N_DIR, ACT, OBS))
        jobs = []
        for d in deltas:
            seed_ctr += 1
            s = seed_ctr % 900
            jobs.append((M + NOISE * d, mean, std, s, 1.0))
            jobs.append((M - NOISE * d, mean, std, s, 1.0))
        res = pool.map(rollout, jobs)
        r = np.array([x[0] for x in res]).reshape(N_DIR, 2)
        for x in res:
            S1 += x[1]; S2 += x[2]; CNT += x[3]
        mx = r.max(1)
        idx = np.argsort(-mx)[:TOP_B]
        sig = r[idx].std() + 1e-8
        g = sum((r[i, 0] - r[i, 1]) * deltas[i] for i in idx)
        M = M + STEP / (TOP_B * sig) * g
        mean = S1 / CNT
        std = np.sqrt(np.maximum(S2 / CNT - mean ** 2, 1e-4))
        if it % 5 == 0:
            ev = pool.map(rollout, [(M, mean, std, 900 + k, 0.0) for k in range(20)])
            sc = sum(e[4] for e in ev); ret = np.mean([e[0] for e in ev])
            if (sc, ret) > (best[0], best[1]):
                best = (sc, ret, M.copy(), mean.copy(), std.copy())
            print(f"it {it} t={time.time()-T0:.0f}s train_ret={r.mean():.1f} "
                  f"eval_ret={ret:.1f} succ={sc}/20 best={best[0]}/20", flush=True)
    pool.close()
    _, _, M, mean, std = best
    np.savez(os.path.join(HERE, "policy_weights.npz"), W=M, mean=mean, std=std)
    with open(os.path.join(HERE, "policy.py"), "w") as f:
        f.write('''import os, numpy as np
_d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_weights.npz"))
_W, _m, _s = _d["W"], _d["mean"], _d["std"]

def reset():
    pass

def act(obs):
    o = (np.asarray(obs, dtype=np.float64) - _m) / _s
    return np.clip(_W @ o, -1.0, 1.0).tolist()
''')
    print(f"done t={time.time()-T0:.0f}s best succ={best[0]}/20 ret={best[1]:.1f}", flush=True)

if __name__ == "__main__":
    main()
