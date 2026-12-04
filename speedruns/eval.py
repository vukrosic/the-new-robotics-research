"""Evaluate a policy folder on a task's eval seeds.
python -m speedruns.eval --task reach --policy path/to/folder [--seeds 100] [--clock real|paused]"""
import argparse
import json

from speedruns.common import evaluate, load_task

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--clock", default="real", choices=["real", "paused"])
    a = ap.parse_args()
    t = load_task(a.task)
    print(json.dumps(evaluate(t, a.policy, t.EVAL_SEEDS[:a.seeds], clock=a.clock)))
