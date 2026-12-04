import numpy as np
state = {"phase": 0}

def reset():
    state["phase"] = 0

def act(obs):
    o, goal = obs["observation"], obs["desired_goal"]
    grip, puck = o[0:3], o[3:6]
    a = np.zeros(4)
    d = goal[:2] - puck[:2]
    d = d / (np.linalg.norm(d) + 1e-9)
    if state["phase"] == 0:                      # go 6 cm behind the puck
        behind = puck.copy()
        behind[:2] -= 0.06 * d
        err = behind - grip
        a[:3] = 10 * err
        if np.linalg.norm(err) < 0.01:
            state["phase"] = 1
    elif np.linalg.norm(puck[:2] - grip[:2]) < 0.1:   # push along the line
        a[:2] = d
        a[2] = 10 * (puck[2] - grip[2])
    return np.clip(a, -1, 1)
