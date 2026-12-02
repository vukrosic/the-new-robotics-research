"""Behaviour-cloning baseline for question 12. How many demonstrations does a learned policy need to match LLM-written code on Push?

- Behaviour cloning (learned_policy.py) with N = 1, 3, 10, 30, 100 scripted demos.
- The LLM-written policy comes from the recorded transcript
  harnesses/replays/llm_writes_code__push.json (replayed, no API call).
- Every method is scored on the same 50 evaluation seeds (0..49).
Writes results/sweep.jsonl and results/sweep.png (plot only if matplotlib is installed).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from envs import make  # noqa: E402
from harnesses.backends import ReplayBackend  # noqa: E402
from harnesses.llm_writes_code import LLMWritesCode, run_code_episode  # noqa: E402
from harnesses.scripted import push_policy  # noqa: E402
from harnesses.base import run_episode  # noqa: E402
from learned_policy import train_and_eval  # noqa: E402

DEMOS = [1, 3, 10, 30, 100]
EVAL_SEEDS = list(range(50))


def llm_code_result(env):
    backend = ReplayBackend("llm_writes_code", "push")
    h = LLMWritesCode()
    code, st = h.design(env, backend)
    t0 = time.perf_counter()
    outs = [run_code_episode(env, s, code) for s in EVAL_SEEDS]
    return {
        "method": "llm_writes_code", "model": backend.model, "n_demos": 0,
        "success": sum(o["success"] for o in outs) / len(outs),
        "score": sum(o["score"] for o in outs) / len(outs),
        "llm_calls": st["calls"], "tokens": st["tin"] + st["tout"], "usd_once": round(st["usd"], 6),
        "eval_s": round(time.perf_counter() - t0, 2), "episodes": len(outs),
    }


def main():
    env = make("push")
    t_all = time.perf_counter()
    rows = []
    llm = llm_code_result(env)
    rows.append(llm)
    exp = [run_episode(env, s, push_policy) for s in EVAL_SEEDS]
    rows.append({"method": "scripted_expert", "n_demos": 0, "episodes": len(exp),
                 "success": sum(o["success"] for o in exp) / len(exp),
                 "score": sum(o["score"] for o in exp) / len(exp)})
    for n in DEMOS:
        rows.append(train_and_eval(n, EVAL_SEEDS))

    print(f"Push, {len(EVAL_SEEDS)} evaluation episodes (seeds 0-{EVAL_SEEDS[-1]})\n")
    print(f"{'method':<20} {'demos':>6} {'success':>8} {'score':>6} {'train s':>8}  note")
    print("-" * 72)
    for r in rows:
        note = ""
        if r["method"] == "llm_writes_code":
            note = f"{r['model']}, {r['llm_calls']} call(s), {r['tokens']} tokens, ${r['usd_once']:.4f} once"
        elif r["method"] == "behaviour_cloning":
            note = f"{r['samples']} samples, {r['params']} params"
        elif r["method"] == "scripted_expert":
            note = "the demonstrator"
        print(f"{r['method']:<20} {r['n_demos'] or '-':>6} {r['success']:>8.0%} {r['score']:>6.2f} "
              f"{r.get('train_s', ''):>8}  {note}")

    bc = [r for r in rows if r["method"] == "behaviour_cloning"]
    cross = next((r["n_demos"] for r in bc if r["success"] >= llm["success"]), None)
    print()
    if cross is None:
        print(f"Crossover: none. Behaviour cloning stays below the LLM-written code "
              f"({llm['success']:.0%}) up to {DEMOS[-1]} demos.")
    else:
        print(f"Crossover: behaviour cloning first matches the LLM-written code "
              f"({llm['success']:.0%} success) at {cross} demos.")

    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(os.path.join(out_dir, "sweep.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "crossover_demos": cross, "time": stamp}) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r["n_demos"] for r in bc], [r["success"] for r in bc], "o-",
                label="behaviour cloning (numpy MLP)")
        ax.axhline(llm["success"], color="C1", ls="--", label=f"LLM-written code ({llm['model']})")
        ax.set_xscale("log")
        ax.set_xlabel("expert demonstrations")
        ax.set_ylabel(f"success rate ({len(EVAL_SEEDS)} episodes)")
        ax.set_ylim(-0.03, 1.05)
        ax.set_title("Push: demos needed to match LLM-written code")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "sweep.png"), dpi=120)
        print("wrote results/sweep.jsonl and results/sweep.png")
    except ImportError:
        print("wrote results/sweep.jsonl (matplotlib not installed, no plot)")
    print(f"total time {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
