"""train.py - distill a tuned analytic reaching expert into an MLP with DAgger, then write policy.py.

Pipeline (all CPU, ~2-4 min):
  1. Grid-search two analytic experts (IK+joint PD, damped-least-squares+PD) on seeds 0-59.
  2. Collect noisy expert rollouts (seeds 0-599), train MLP (behavior cloning).
  3. DAgger rounds: roll out the MLP, label visited states with the expert, retrain.
  4. Evaluate the MLP on seeds 900-999 each round, keep the best weights.
  5. Write policy_weights.npz and policy.py (pure-numpy forward pass, ~50 us per act()).
The final policy is the MLP only; the expert is used only to produce labels.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
L1, L2 = 0.1, 0.11
torch.set_num_threads(4)
torch.manual_seed(0)
RNG = np.random.default_rng(0)


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------- analytic experts (labels only, vectorized over obs batch) ----------------
def expert_ik(O, kp, kd, lam=None):
    q1 = np.arctan2(O[:, 2], O[:, 0])
    q2 = np.arctan2(O[:, 3], O[:, 1])
    t = O[:, 4:6]
    d = np.clip(np.linalg.norm(t, axis=1), abs(L2 - L1) + 1e-3, L1 + L2 - 1e-4)
    c = np.clip((d ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1.0, 1.0)
    a = np.arccos(c)
    th = np.arctan2(t[:, 1], t[:, 0])
    best_q1d = np.zeros_like(q1)
    best_q2d = np.zeros_like(q2)
    best_cost = np.full_like(q1, np.inf)
    for sgn in (1.0, -1.0):
        q2d = np.clip(sgn * a, -2.95, 2.95)
        q1d = th - np.arctan2(L2 * np.sin(q2d), L1 + L2 * np.cos(q2d))
        cost = np.abs(wrap(q1d - q1)) + np.abs(q2d - q2)
        m = cost < best_cost
        best_cost = np.where(m, cost, best_cost)
        best_q1d = np.where(m, q1d, best_q1d)
        best_q2d = np.where(m, q2d, best_q2d)
    e = np.stack([wrap(best_q1d - q1), best_q2d - q2], 1)
    u = kp * e - kd * O[:, 6:8]
    return np.clip(u, -1.0, 1.0)


def expert_dls(O, kp, kd, lam=1e-4):
    c1, c2, s1, s2 = O[:, 0], O[:, 1], O[:, 2], O[:, 3]
    c12 = c1 * c2 - s1 * s2
    s12 = s1 * c2 + c1 * s2
    J = np.zeros((O.shape[0], 2, 2))
    J[:, 0, 0] = -L1 * s1 - L2 * s12
    J[:, 0, 1] = -L2 * s12
    J[:, 1, 0] = L1 * c1 + L2 * c12
    J[:, 1, 1] = L2 * c12
    e = -O[:, 8:10]
    A = J @ np.transpose(J, (0, 2, 1)) + lam * np.eye(2)[None]
    y = np.linalg.solve(A, e[:, :, None])
    dq = (np.transpose(J, (0, 2, 1)) @ y)[:, :, 0]
    dq = np.clip(dq, -1.5, 1.5)
    u = kp * dq - kd * O[:, 6:8]
    return np.clip(u, -1.0, 1.0)


# ---------------- rollouts ----------------
ENV = gym.make("Reacher-v5")


def rollout(policy_fn, seed, noise=0.0, label_fn=None):
    obs, _ = ENV.reset(seed=int(seed))
    X, Y = [], []
    for _ in range(50):
        a = np.asarray(policy_fn(obs[None])[0], dtype=np.float64)
        if label_fn is not None:
            X.append(obs.copy())
            Y.append(label_fn(obs[None])[0])
        if noise > 0:
            a = a + RNG.normal(0, noise, 2)
        a = np.clip(a, -1, 1)
        obs, _, term, trunc, _ = ENV.step(a)
        if term:
            break
    dist = float(np.linalg.norm(obs[8:10]))
    return dist, X, Y


def evaluate(policy_fn, seeds):
    dists = np.array([rollout(policy_fn, s)[0] for s in seeds])
    return float((dists < 0.02).mean()), float(np.median(dists))


# ---------------- 1. tune expert ----------------
log("tuning analytic experts on seeds 0-59")
cands = []
for kp in (0.5, 1.0, 2.0, 3.0):
    for kd in (0.05, 0.1, 0.15, 0.25):
        cands.append(("ik", kp, kd, None))
        for lam in (1e-4, 1e-3):
            cands.append(("dls", kp, kd, lam))
best = None
tune_seeds = range(0, 60)
for name, kp, kd, lam in cands:
    if time.time() - T0 > 40:
        log("expert tuning time cap reached")
        break
    fn = expert_ik if name == "ik" else expert_dls
    pf = (lambda O, fn=fn, kp=kp, kd=kd, lam=lam: fn(O, kp, kd, lam if lam else 1e-4))
    sr, md = evaluate(pf, tune_seeds)
    key = (sr, -md)
    if best is None or key > best[0]:
        best = (key, name, kp, kd, lam)
        log(f"  new best expert {name} kp={kp} kd={kd} lam={lam}: success={sr:.2f} median_dist={md:.4f}")
_, EN, EKP, EKD, ELAM = best
_efn = expert_ik if EN == "ik" else expert_dls


def EXPERT(O):
    return _efn(O, EKP, EKD, ELAM if ELAM else 1e-4)


sr, md = evaluate(EXPERT, range(900, 1000))
log(f"chosen expert {EN} kp={EKP} kd={EKD} lam={ELAM}: eval seeds 900-999 success={sr:.2f} median={md:.4f}")

# ---------------- 2. expert data ----------------
Xs, Ys = [], []
for s in range(0, 600):
    noise = [0.0, 0.1, 0.3][s % 3]
    _, X, Y = rollout(EXPERT, s, noise=noise, label_fn=EXPERT)
    Xs += X
    Ys += Y
log(f"collected {len(Xs)} expert samples")


# ---------------- MLP ----------------
class MLP(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, 2),
        )

    def forward(self, x):
        return self.net(x)


X0 = np.array(Xs, dtype=np.float32)
MU = X0.mean(0)
SD = X0.std(0) + 1e-3
model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def train(epochs, lr_max):
    X = torch.tensor((np.array(Xs, dtype=np.float32) - MU) / SD)
    Y = torch.tensor(np.array(Ys, dtype=np.float32))
    n = X.shape[0]
    steps = epochs * ((n + 511) // 512)
    sched_i = 0
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 512):
            lr = 1e-5 + 0.5 * (lr_max - 1e-5) * (1 + np.cos(np.pi * sched_i / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            sched_i += 1
            idx = perm[i:i + 512]
            loss = ((model(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if ep == epochs - 1 or ep % 10 == 0:
            log(f"    epoch {ep + 1}/{epochs} mse={tot / n:.5f} n={n}")


def np_weights():
    sd = model.state_dict()
    return {k.replace(".", "_"): v.detach().numpy().copy() for k, v in sd.items()}


def np_forward(W, O):
    h = (O.astype(np.float32) - MU) / SD
    for i in (0, 2, 4):
        h = h @ W[f"net_{i}_weight"].T + W[f"net_{i}_bias"]
        h = h / (1 + np.exp(-h))
    h = h @ W["net_6_weight"].T + W["net_6_bias"]
    return np.clip(h, -1, 1)


# ---------------- 3. BC + DAgger ----------------
log("round 0: behavior cloning")
train(40, 1e-3)
W = np_weights()
best_sr, best_md = evaluate(lambda O: np_forward(W, O), range(900, 1000))
best_W = W
log(f"round 0 NN eval success={best_sr:.2f} median={best_md:.4f}")

seed_ptr = 600
rnd = 1
while time.time() - T0 < 210 and seed_ptr < 900:
    W = np_weights()
    t_r = time.time()
    for s in range(seed_ptr, seed_ptr + 75):
        noise = [0.0, 0.05, 0.15][s % 3]
        _, X, Y = rollout(lambda O: np_forward(W, O), s, noise=noise, label_fn=EXPERT)
        Xs += X
        Ys += Y
    seed_ptr += 75
    log(f"round {rnd}: DAgger data now {len(Xs)} samples ({time.time() - t_r:.1f}s collecting)")
    train(25, 5e-4)
    W = np_weights()
    sr, md = evaluate(lambda O: np_forward(W, O), range(900, 1000))
    log(f"round {rnd} NN eval success={sr:.2f} median={md:.4f}")
    if (sr, -md) >= (best_sr, -best_md):
        best_sr, best_md, best_W = sr, md, W
    rnd += 1

log(f"best NN success on seeds 900-999: {best_sr:.2f} (median dist {best_md:.4f})")

# ---------------- 4. write outputs ----------------
np.savez(os.path.join(HERE, "policy_weights.npz"), mu=MU, sd=SD, **best_W)

POLICY = '''import os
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
'''
with open(os.path.join(HERE, "policy.py"), "w") as f:
    f.write(POLICY)

# sanity check of the written file
import importlib.util
spec = importlib.util.spec_from_file_location("policy_check", os.path.join(HERE, "policy.py"))
pol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pol)
t_a = time.time()
sr, md = evaluate(lambda O: np.array([pol.act(O[0])]), range(900, 1000))
log(f"policy.py check: success={sr:.2f} median={md:.4f}, act() avg {(time.time() - t_a) / 5000 * 1e6:.0f} us incl. sim")
log("done")
