"""Track 1: when does code written once stop working, so the LLM must decide every step?

Grid of 7 cells, from easy to hard:
  push n_blocks = 1, 2, 4; push with the block knocked away at step 100;
  moving_target with target speed 0, 0.5 and 1.0 times the robot's max speed.
In each cell:
  scripted         hand-written reference, 20 episodes
  llm_writes_code  one write + at most one rewrite, then 20 episodes (seeds 0-19)
  llm_every_step   LLM decides every 20 steps, 2 episodes (seeds 0-1)

Default: replay recorded transcripts from harnesses/replays/ (free, no network).
--record: call the real `claude` CLI (Haiku) for cells that have no replay yet, under a hard
budget (new calls and dollars). A cell is skipped, not cut short, if its worst case would
cross the budget.
Writes results/sweep.jsonl.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from envs import make  # noqa: E402
from harnesses.backends import (REPLAY_DIR, ClaudeCLIBackend, CommandBackend,  # noqa: E402
                                RecordingBackend, ReplayBackend, replay_path)
from harnesses.llm_every_step import LLMEveryStep  # noqa: E402
from harnesses.llm_writes_code import LLMWritesCode  # noqa: E402
from harnesses.run import replay_tag  # noqa: E402
from harnesses.scripted import Scripted  # noqa: E402

CELLS = [
    ("push, 1 block", "push", {}),
    ("push, 2 blocks", "push", {"n_blocks": 2}),
    ("push, 4 blocks", "push", {"n_blocks": 4}),
    ("push, knocked at step 100", "push", {"knock_at": 100}),
    ("target still (speed 0)", "moving_target", {"target_speed": 0.0}),
    ("target speed 0.5", "moving_target", {"target_speed": 0.5}),
    ("target speed 1.0", "moving_target", {"target_speed": 1.0}),
]
CODE_EPISODES, STEP_EPISODES, DECIDE_EVERY = 20, 2, 20
EVERY_STEP_PRIORITY = [0, 6, 3, 1, 2, 5, 4]  # cell indices: recorded first to last
MAX_NEW_CALLS, MAX_NEW_USD = 120, 0.30  # budget for recordings beyond the original v0 replays


def new_spend(replay_dir):
    """Calls and dollars in replay files for non-default settings (recorded for this track)."""
    calls, usd = 0, 0.0
    for f in glob.glob(os.path.join(replay_dir, "*__*__*.json")):
        d = json.load(open(f))
        calls += len(d["calls"])
        usd += sum(c["usd"] for c in d["calls"])
    return calls, usd


def worst_calls(harness, env):
    if isinstance(harness, LLMWritesCode):
        return 2
    return STEP_EPISODES * math.ceil(env.max_steps / harness.decide_every)


def summarize(cell, way, rows, model, note=""):
    n = len(rows)
    succ = sum(r["success"] for r in rows)
    calls = sum(r["llm_calls"] for r in rows)
    usd = sum(r["usd"] for r in rows)
    return {
        "cell": cell, "way": way, "model": model, "episodes": n, "successes": succ,
        "success": succ / n if n else None, "score": sum(r["score"] for r in rows) / n if n else None,
        "llm_calls": calls, "usd": round(usd, 6),
        "calls_per_success": (calls / succ) if succ else None,
        "usd_per_success": (usd / succ) if succ else None,
        "llm_s": round(sum(r.get("llm_s", 0.0) for r in rows), 2), "note": note,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true", help="record missing cells with the claude CLI")
    p.add_argument("--model", default="haiku")
    p.add_argument("--only", type=int, nargs="*", help="cell indices to run (default: all)")
    p.add_argument("--ways", default="scripted,llm_writes_code,llm_every_step")
    p.add_argument("--test-command", default=None,
                   help="testing only: a fake LLM command; recordings go to --replay-dir")
    p.add_argument("--replay-dir", default=REPLAY_DIR)
    args = p.parse_args(argv)
    ways = args.ways.split(",")
    t_all = time.perf_counter()
    summaries = []
    skipped = []
    cells = [c for i, c in enumerate(CELLS) if args.only is None or i in args.only]
    # record code cells first (cheap), then every-step cells in priority order, so that if the
    # budget runs out the least informative cell (target still) is the one left out
    step_order = sorted(cells, key=lambda c: EVERY_STEP_PRIORITY.index(CELLS.index(c)))
    order = [(w, c) for w in ["scripted", "llm_writes_code"] if w in ways for c in cells]
    if "llm_every_step" in ways:
        order += [("llm_every_step", c) for c in step_order]
    for way, (label, env_name, kw) in order:
        env = make(env_name, **kw)
        if way == "scripted":
            rows = Scripted().run(env, list(range(CODE_EPISODES)))
            summaries.append(summarize(label, way, rows, "none"))
            continue
        h = LLMWritesCode() if way == "llm_writes_code" else LLMEveryStep(decide_every=DECIDE_EVERY)
        seeds = list(range(CODE_EPISODES if way == "llm_writes_code" else STEP_EPISODES))
        tag = replay_tag(h, env)
        path = replay_path(way, env_name, tag).replace(REPLAY_DIR, args.replay_dir)
        if os.path.exists(path):
            backend = ReplayBackend(way, env_name, path=path)
            rows = h.run(env, seeds, backend)
            summaries.append(summarize(label, way, rows, backend.model))
            continue
        if not args.record:
            skipped.append(f"{label} / {way}: no replay file {os.path.relpath(path, ROOT)}")
            summaries.append(summarize(label, way, [], "-", note="no replay"))
            continue
        calls, usd = new_spend(args.replay_dir)
        need = worst_calls(h, env)
        if calls + need > MAX_NEW_CALLS or usd + need * 0.003 > MAX_NEW_USD:
            skipped.append(f"{label} / {way}: budget ({calls} calls, ${usd:.3f} spent; "
                           f"worst case needs {need} more)")
            summaries.append(summarize(label, way, [], "-", note="over budget, not recorded"))
            continue
        live = (CommandBackend(args.test_command) if args.test_command
                else ClaudeCLIBackend(args.model))
        backend = RecordingBackend(live, way, env_name, tag)
        t0 = time.perf_counter()
        rows = h.run(env, seeds, backend)
        backend.save(path)
        print(f"recorded {len(backend.calls)} calls (${sum(c['usd'] for c in backend.calls):.4f}, "
              f"{time.perf_counter() - t0:.0f} s) -> {os.path.relpath(path, ROOT)}", flush=True)
        summaries.append(summarize(label, way, rows, backend.model))

    # ---- table, in cell order
    by = {(s["cell"], s["way"]): s for s in summaries}
    print(f"\nTrack 1: code once vs every step. scripted and llm_writes_code: {CODE_EPISODES} episodes; "
          f"llm_every_step: {STEP_EPISODES} episodes, one decision per {DECIDE_EVERY} steps.\n")
    hdr = (f"{'cell':<27} {'way':<16} {'eps':>4} {'success':>8} {'calls':>6} "
           f"{'calls/success':>14} {'usd/success':>12}")
    print(hdr)
    print("-" * len(hdr))
    for label, _, _ in cells:
        for way in ["scripted", "llm_writes_code", "llm_every_step"]:
            s = by.get((label, way))
            if s is None:
                continue
            if not s["episodes"]:
                print(f"{label:<27} {way:<16} {'-':>4} {s['note']}")
                continue
            cps = "-" if way == "scripted" else (
                f"{s['calls_per_success']:.2f}" if s["calls_per_success"] is not None else "no success")
            ups = "-" if way == "scripted" else (
                f"{s['usd_per_success']:.5f}" if s["usd_per_success"] is not None else "no success")
            print(f"{label:<27} {way:<16} {s['episodes']:>4} {s['success']:>8.0%} {s['llm_calls']:>6} "
                  f"{cps:>14} {ups:>12}")

    # ---- one-line answer
    first = None
    compared = 0
    for label, _, _ in cells:
        c, e = by.get((label, "llm_writes_code")), by.get((label, "llm_every_step"))
        if not c or not e or not c["episodes"] or not e["episodes"]:
            continue
        compared += 1
        if c["success"] < e["success"]:
            first = (label, c["success"], e["success"])
            break
    print()
    if first:
        print(f"Answer: code written once first falls below every-step decisions at '{first[0]}' "
              f"({first[1]:.0%} vs {first[2]:.0%}).")
    else:
        print(f"Answer: in {compared} compared cells, code written once never fell below every-step "
              f"decisions (every step: {STEP_EPISODES} episodes per cell, so small differences are noise).")
    for s in skipped:
        print("skipped:", s)

    if args.only is None and args.replay_dir == REPLAY_DIR:
        out = os.path.join(HERE, "results", "sweep.jsonl")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(out, "w") as f:
            for s in summaries:
                f.write(json.dumps({**s, "time": stamp}) + "\n")
        print(f"wrote {os.path.relpath(out, ROOT)}")
    calls, usd = new_spend(args.replay_dir)
    print(f"recorded for this track so far: {calls} Haiku calls, ${usd:.4f} "
          f"(budget {MAX_NEW_CALLS} calls, ${MAX_NEW_USD:.2f})")
    print(f"total time {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
