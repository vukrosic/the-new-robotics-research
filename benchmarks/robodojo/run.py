"""RoboDojo stub: serve a harness from harnesses/ as a RoboDojo policy server.

RoboDojo runs the simulator as a client. It sends observations over WebSocket to a policy
server and gets actions back. So here the harness sits inside the server, not around an env.
Physics pauses while the server thinks, so this setup cannot answer question 16 on its own.

TODO (all of these):
  - Take the server skeleton and obs/action dict format from XPolicyLab
    (https://github.com/XPolicyLab/XPolicyLab, "Standard Data Formats").
  - Actions are absolute next-frame targets; end-effector poses are [x, y, z, qw, qx, qy, qz].
  - obs_to_text: robot state is numeric; RoboDojo gives camera images, not object poses,
    so a text-only harness needs an image-reading step (TODO).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv


class RoboDojoTextView(BenchEnv):
    """Not a real env: holds the task text and formats observations for the harness."""
    name = "robodojo"
    action_dim = 7  # TODO: confirm per embodiment (Piper, Piper X, ARX X5 are dual-arm setups)

    def describe(self):
        return f"RoboDojo task {self.task}. TODO: paste the task instruction and action format."


def get_action(view: RoboDojoTextView, obs: dict, backend) -> list:
    """Called by the policy server for each observation. TODO: wire into XPolicyLab server."""
    from harnesses.llm_every_step import SYSTEM, parse_action
    prompt = f"{view.describe()}\nObservation: {view.obs_to_text(obs)}\nReply with JSON."
    reply = backend.complete(prompt, SYSTEM)
    a = parse_action(reply.text)  # TODO: parse a full 7-D (or 14-D dual-arm) target instead
    return list(view.map_action(a or (0.0, 0.0)))


if __name__ == "__main__":
    print("Stub. Install with benchmarks/robodojo/get.sh, then wrap get_action() in an "
          "XPolicyLab policy server and start the RoboDojo client against it.")
