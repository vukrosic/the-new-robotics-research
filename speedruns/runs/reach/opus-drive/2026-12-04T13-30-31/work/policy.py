import re
TASK = 'Task: reach.\nSimulator: MuJoCo through Gymnasium, `gymnasium.make("Reacher-v5")` (installed; numpy, torch, mujoco also available).\nA planar 2-joint arm (link lengths 0.1 m and 0.11 m to the fingertip) must move its fingertip onto a target.\nEach episode: env.reset(seed=s) places the arm and a random target within 0.2 m of the base. 50 steps, 0.02 s each (1 s total).\nObservation, 10 floats:\n  [0:2] cos(q1), cos(q2)   joint angles\n  [2:4] sin(q1), sin(q2)\n  [4:6] target x, y (m)\n  [6:8] joint velocities q1\', q2\' (rad/s)\n  [8:10] fingertip minus target, x and y (m)\nAction: 2 joint torques, each in [-1, 1] (clipped).\nSuccess: fingertip within 0.02 m of the target at the last (50th) step.\nScore: success rate over 100 hidden-from-design eval seeds. Seeds 0-999 are free for design and training.\nReal-time clock: if your act() call takes longer than 0.02 s, the simulation keeps running with your previous action\nfor the elapsed time before your new action applies (the first action before any act() returns is zero torque).\nDeliverable: a file `policy.py` in the working folder with\n  def act(obs) -> sequence of 2 floats\n  optional def reset()  (called at the start of each episode)\n  optional def setup(llm) (called once before evaluation; llm(prompt, system="") -> str, if the policy needs an LLM at run time)\npolicy.py may load other files from the working folder (use paths relative to its own location).\n'
_llm = None
SYSTEM = "You control a robot arm in real time. Reply with only two numbers: torque1 torque2, each in [-1, 1]."

def setup(llm):
    global _llm
    _llm = llm

def act(obs):
    txt = _llm(TASK + "\nCurrent observation: " + ", ".join(f"{x:.4f}" for x in obs)
               + "\nNext action (torque1 torque2):", SYSTEM)
    nums = re.findall(r"-?\d+(?:\.\d+)?", txt)
    return [float(nums[0]), float(nums[1])] if len(nums) >= 2 else [0.0, 0.0]
