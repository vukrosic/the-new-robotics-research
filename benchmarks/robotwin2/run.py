"""RoboTwin 2.0 stub. Pixel Code Policy (arXiv 2611.40331) reports code policies beating
neural policies on 50 RoboTwin 2.0 tasks, so this is the home for questions 1, 9 and 12
at full scale.

RoboTwin evaluates a policy folder (or an XPolicyLab policy server). The harness sits in
that policy. TODO: copy the exact hook names from the RoboTwin docs ("Deploy your policy");
the names below are placeholders.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root
from benchmarks.adapter import BenchEnv


class RoboTwinTextView(BenchEnv):
    name = "robotwin2"
    action_dim = 14   # dual-arm: 2 x (6 joints + gripper). TODO: confirm per embodiment.

    def describe(self):
        return f"RoboTwin 2.0 task {self.task}. TODO: instruction text and action format."


def policy_step(view, observation, backend):
    """Placeholder for RoboTwin's per-step policy hook. TODO: rename to the real hook."""
    from harnesses.llm_every_step import SYSTEM, parse_action
    reply = backend.complete(f"{view.describe()}\nObservation: {view.obs_to_text(observation)}",
                             SYSTEM)
    return view.map_action(parse_action(reply.text) or (0.0, 0.0))


if __name__ == "__main__":
    print("Stub. Install with benchmarks/robotwin2/get.sh, then put policy_step() in a "
          "RoboTwin policy folder or XPolicyLab server.")
