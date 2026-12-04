# Fixed Raibert-style hopping controller for Hopper-v5. No learning, search, simulation or LLM.
# Sign conventions (hinge axes are -y): positive torso angle = leaning back,
# positive thigh angle = foot forward, leg angle <= 0 (knee bend), foot angle in [-0.785, 0.785].
import numpy as np

V_DES = 0.6          # target forward speed (m/s); success needs >= 0.25 average
Z_STANCE = 1.22      # below this the hopper is treated as in stance / about to touch down

_state = {"phase": "stance", "t": 0, "vx_f": 0.0}


def reset():
    _state["phase"] = "stance"
    _state["t"] = 0
    _state["vx_f"] = 0.0


def _pd(err, derr, kp, kd):
    return kp * err + kd * derr


def act(obs):
    z, th = obs[0], obs[1]
    q_thigh, q_leg, q_foot = obs[2], obs[3], obs[4]
    vx, vz, wth = obs[5], obs[6], obs[7]
    dq_thigh, dq_leg, dq_foot = obs[8], obs[9], obs[10]

    s = _state
    s["t"] += 1
    s["vx_f"] = 0.9 * s["vx_f"] + 0.1 * vx

    # phase detection from torso height and vertical velocity
    if z > Z_STANCE + 0.03 and vz > -0.2:
        s["phase"] = "flight"
    elif z < Z_STANCE:
        s["phase"] = "stance"

    th_des = -0.06  # slight forward lean

    if s["phase"] == "flight":
        # foot placement: put foot forward of neutral in proportion to speed, more if too fast
        q_thigh_des = -th + 0.12 * vx + 0.10 * (vx - V_DES)
        q_thigh_des = float(np.clip(q_thigh_des, -0.6, 0.0))
        u_thigh = _pd(q_thigh_des - q_thigh, -dq_thigh, 3.0, 0.15)
        u_leg = _pd(-0.15 - q_leg, -dq_leg, 3.0, 0.1)      # nearly straight leg for touchdown
        u_foot = _pd(0.0 - q_foot, -dq_foot, 2.0, 0.05)
    else:
        # stance: hip balances torso (reaction torque on torso is -u_thigh)
        u_thigh = _pd(th - th_des, wth, 6.0, 0.5)
        # knee: compress then extend to inject energy for the next hop
        if vz < 0:
            u_leg = _pd(-0.35 - q_leg, -dq_leg, 2.0, 0.1)
        else:
            u_leg = _pd(0.0 - q_leg, -dq_leg, 4.0, 0.05) + 0.3
        # ankle push-off to add forward speed when slow
        u_foot = _pd(0.0 - q_foot, -dq_foot, 1.5, 0.05) - 0.4 * (V_DES - s["vx_f"])

    # extra torso-angle safety term in every phase
    if abs(th) > 0.12:
        u_thigh += 4.0 * (th - th_des)

    return [float(np.clip(u_thigh, -1, 1)),
            float(np.clip(u_leg, -1, 1)),
            float(np.clip(u_foot, -1, 1))]
