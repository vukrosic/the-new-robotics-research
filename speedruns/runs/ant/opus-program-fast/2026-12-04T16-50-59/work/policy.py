import numpy as np

DT = 0.05
FREQ = 1.6
W = 2 * np.pi * FREQ
HIP_AMP = 0.5
ANK_AMP = 0.3
HIP_SIGN = np.array([1.0, 1.0, -1.0, -1.0])
ANK_MID = np.array([0.8, -0.8, -0.8, 0.8])
ANK_SIGN = np.array([1.0, -1.0, -1.0, 1.0])
PHASE = np.array([0.0, np.pi, 0.0, np.pi])
KP_HIP, KD_HIP = 5.0, 0.15
KP_ANK, KD_ANK = 5.0, 0.15
COMBOS = [(1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)]
WIN = 50

state = {}


def reset():
    state["t"] = 0
    state["ci"] = 0
    state["scores"] = []
    state["vsum"] = 0.0
    state["n"] = 0
    state["locked"] = False
    state["bad"] = 0


reset()


def act(obs):
    obs = np.asarray(obs, dtype=float)
    t = state["t"] * DT
    state["t"] += 1
    q = obs[5:13]
    qd = obs[19:27]
    vx = obs[13]

    state["vsum"] += vx
    state["n"] += 1
    if state["n"] >= WIN:
        mv = state["vsum"] / state["n"]
        state["vsum"] = 0.0
        state["n"] = 0
        if not state["locked"]:
            state["scores"].append(mv)
            if mv > 0.35:
                state["locked"] = True
            elif len(state["scores"]) < len(COMBOS):
                state["ci"] += 1
            else:
                state["ci"] = int(np.argmax(state["scores"]))
                state["locked"] = True
        else:
            if mv < 0.05:
                state["bad"] += 1
                if state["bad"] >= 2:
                    state["locked"] = False
                    state["scores"] = []
                    state["ci"] = 0
                    state["bad"] = 0
            else:
                state["bad"] = 0

    d, ad = COMBOS[state["ci"]]
    ramp = min(1.0, t / 1.0)
    ph = W * t + PHASE
    hip_t = d * HIP_SIGN * HIP_AMP * ramp * np.sin(ph)
    ank_t = ANK_MID + ad * ANK_SIGN * ANK_AMP * ramp * np.cos(ph)
    hip_t = np.clip(hip_t, -0.5, 0.5)
    ank_t = np.where(ANK_MID > 0, np.clip(ank_t, 0.53, 1.2),
                     np.clip(ank_t, -1.2, -0.53))

    hq, aq = q[0::2], q[1::2]
    hqd, aqd = qd[0::2], qd[1::2]
    th = KP_HIP * (hip_t - hq) - KD_HIP * hqd
    ta = KP_ANK * (ank_t - aq) - KD_ANK * aqd
    tq = np.empty(8)
    tq[0::2] = th
    tq[1::2] = ta
    tq = np.clip(tq, -1.0, 1.0)
    a = np.concatenate([tq[6:8], tq[0:2], tq[2:4], tq[4:6]])
    return a.tolist()
