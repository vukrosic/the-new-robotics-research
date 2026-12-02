"""Run harnesses on environments, print a summary table, append rows to results/runs.jsonl.

Examples:
  python -m harnesses.run --env push --harness scripted --episodes 20
  python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20
  python -m harnesses.run --env all --harness all --backend replay --episodes 20 --every-step-episodes 2
  python -m harnesses.run --env push --harness llm_every_step --backend claude_cli --model haiku \\
      --episodes 2 --record          # live calls, saved to harnesses/replays/ for free replays
  python -m harnesses.run --env push --env-kw n_blocks=4 --harness scripted --episodes 20
  python -m harnesses.run --env moving_target --env-kw target_speed=1.0,knock_at=100 --harness scripted
  python -m harnesses.run --env catch_ball --harness llm_every_step --backend claude_cli \
      --think-steps 10 --tell-delay --episodes 2     # the world moves on while the LLM thinks
  python -m harnesses.run --env push --harness llm_brain_small_controller --backend claude_cli \
      --stuck-window 40 --episodes 5                 # LLM rewrites a fast controller when stuck
  python -m harnesses.run --env peg_slot --harness llm_calls_tools --backend claude_cli \
      --tools move_to,hold,skill --episodes 5        # LLM plans with tools

Env options (--env-kw): push: n_blocks, knock_at. moving_target: target_speed (multiple of
robot max speed), knock_at, delay_steps. peg_slot: clearance. catch_ball, balance_pole,
shell_game: delay_steps. hidden_goal: view_radius. Each LLM setting has its own replay file;
only push and moving_target have replays, so "--env all" means those two, and "--harness all"
means the three v0 harnesses (the newer ones have no replays yet: run them with a live backend).
"""
import argparse
import json
import os
import time

from envs import CORE, ENVS, make

from .backends import RecordingBackend, make_backend
from .base import BackendError
from .llm_brain_small_controller import LLMBrainSmallController
from .llm_calls_tools import LLMCallsTools
from .llm_every_step import LLMEveryStep
from .llm_writes_code import LLMWritesCode
from .scripted import Scripted

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESSES = ["scripted", "llm_every_step", "llm_writes_code"]   # "--harness all": these have replays
ALL_HARNESSES = HARNESSES + ["llm_brain_small_controller", "llm_calls_tools"]


def build_harness(name, args):
    clock = dict(think_steps=args.think_steps, world_hz=args.world_hz, tell_delay=args.tell_delay)
    if name == "scripted":
        return Scripted()
    if name == "llm_every_step":
        return LLMEveryStep(decide_every=args.decide_every, **clock)
    if name == "llm_writes_code":
        return LLMWritesCode()
    if name == "llm_brain_small_controller":
        return LLMBrainSmallController(replan_every=args.replan_every, stuck_window=args.stuck_window,
                                       max_calls=args.max_calls or 6, **clock)
    if name == "llm_calls_tools":
        return LLMCallsTools(tools=args.tools, max_tool_steps=args.max_tool_steps,
                             max_calls=args.max_calls or 20, **clock)
    raise ValueError(f"unknown harness {name!r}; choose from {ALL_HARNESSES} or all")


def parse_env_kw(text):
    """'n_blocks=4,knock_at=100' -> {'n_blocks': 4, 'knock_at': 100}"""
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, v = part.split("=", 1)
        try:
            out[k.strip()] = int(v)
        except ValueError:
            out[k.strip()] = float(v)
    return out


def replay_tag(harness, env):
    """Replay files are keyed by env setting plus every non-default harness option."""
    parts = [env.tag()] if env.tag() else []
    if hasattr(harness, "tag_parts"):
        parts += harness.tag_parts()
    return "__".join(parts)


def summarize(rows):
    """One line per (harness, env, model): rates and per-episode LLM cost."""
    groups = {}
    for r in rows:
        env_label = r["env"] + (f"[{r['setting']}]" if r.get("setting") else "")
        groups.setdefault((r["harness"], env_label, r["model"], r["backend"]), []).append(r)
    out = []
    for (h, e, m, b), rs in groups.items():
        n = len(rs)
        out.append({
            "harness": h, "env": e, "model": m, "backend": b, "episodes": n,
            "success": sum(r["success"] for r in rs) / n,
            "score": sum(r["score"] for r in rs) / n,
            "calls_ep": sum(r["llm_calls"] for r in rs) / n,
            "tok_ep": sum(r["tokens_in"] + r["tokens_out"] for r in rs) / n,
            "usd_ep": sum(r["usd"] for r in rs) / n,
            "usd_total": sum(r["usd"] for r in rs),
            "llm_s_ep": sum(r.get("llm_s", 0.0) for r in rs) / n,
            "wall_s_ep": sum(r["wall_s"] for r in rs) / n,
        })
    return out


def print_table(summary):
    w = max([14] + [len(s["env"]) for s in summary])
    hdr = (f"{'harness':<16} {'env':<{w}} {'model':<18} {'eps':>4} {'success':>8} {'score':>6} "
           f"{'calls/ep':>9} {'tokens/ep':>10} {'usd/ep':>9} {'usd total':>9} {'llm s/ep':>9}")
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        print(f"{s['harness']:<16} {s['env']:<{w}} {s['model'][:18]:<18} {s['episodes']:>4} "
              f"{s['success']:>8.0%} {s['score']:>6.2f} {s['calls_ep']:>9.2f} {s['tok_ep']:>10.0f} "
              f"{s['usd_ep']:>9.5f} {s['usd_total']:>9.4f} {s['llm_s_ep']:>9.2f}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="push", help="push | moving_target | all")
    p.add_argument("--harness", default="scripted", help=" | ".join(ALL_HARNESSES) + " | all")
    p.add_argument("--backend", default="replay", help="replay | claude_cli | codex_cli | command")
    p.add_argument("--model", default="haiku", help="model for live backends (claude_cli: haiku, sonnet, opus, ...)")
    p.add_argument("--command", default=None, help="shell command for --backend command")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--every-step-episodes", type=int, default=None,
                   help="episodes for llm_every_step when --harness all (default: --episodes)")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--decide-every", type=int, default=20)
    p.add_argument("--think-steps", type=int, default=0,
                   help="thinking clock: an LLM answer takes effect this many steps after its call")
    p.add_argument("--world-hz", type=float, default=None,
                   help="thinking clock from measured latency: delay steps = latency_s * world_hz")
    p.add_argument("--tell-delay", action="store_true", help="tell the LLM how late its answer lands")
    p.add_argument("--replan-every", type=int, default=0,
                   help="llm_brain_small_controller: rewrite the controller every N steps (0 = off)")
    p.add_argument("--stuck-window", type=int, default=40,
                   help="llm_brain_small_controller: rewrite when score has not risen for N steps (0 = off)")
    p.add_argument("--max-calls", type=int, default=None,
                   help="LLM calls per episode (brain default 6, tools default 20)")
    p.add_argument("--tools", default="move_to,hold,skill", help="llm_calls_tools: tool subset")
    p.add_argument("--max-tool-steps", type=int, default=50, help="llm_calls_tools: steps per tool call cap")
    p.add_argument("--delay-steps", type=int, default=0, help="observation delay (moving_target only)")
    p.add_argument("--env-kw", default="", help="env options, e.g. n_blocks=4,knock_at=100")
    p.add_argument("--record", action="store_true", help="save live LLM calls to harnesses/replays/")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "runs.jsonl"))
    p.add_argument("--no-log", action="store_true", help="do not append rows to --out")
    args = p.parse_args(argv)

    envs = list(CORE) if args.env == "all" else [args.env]
    harnesses = HARNESSES if args.harness == "all" else [args.harness]
    run_id = time.strftime("%Y%m%dT%H%M%S")
    all_rows = []
    t_start = time.perf_counter()
    for env_name in envs:
        kw = parse_env_kw(args.env_kw)
        if env_name == "moving_target" and args.delay_steps:
            kw["delay_steps"] = args.delay_steps
        for h_name in harnesses:
            env = make(env_name, **kw)
            harness = build_harness(h_name, args)
            n = args.episodes
            if h_name == "llm_every_step" and args.every_step_episodes is not None:
                n = args.every_step_episodes
            seeds = list(range(args.seed_start, args.seed_start + n))
            backend = None
            tag = replay_tag(harness, env)
            if harness.needs_llm:
                try:
                    backend = make_backend(args.backend, h_name, env_name, args.model, args.command, tag)
                except FileNotFoundError as e:
                    raise SystemExit(str(e))
                if args.record:
                    if args.backend == "replay":
                        raise SystemExit("--record needs a live backend, not replay")
                    backend = RecordingBackend(backend, h_name, env_name, tag)
            t0 = time.perf_counter()
            try:
                rows = harness.run(env, seeds, backend)
            except BackendError as e:
                raise SystemExit(f"backend error ({h_name} on {env_name}): {e}")
            dt = time.perf_counter() - t0
            if args.record and backend is not None:
                path = backend.save()
                print(f"recorded {len(backend.calls)} calls -> {os.path.relpath(path, ROOT)}")
            for r in rows:
                r["run_id"] = run_id
                if env.tag():
                    r["setting"] = env.tag()
            all_rows += rows
            print(f"  ran {h_name} on {env_name}: {len(rows)} episodes in {dt:.2f} s")
    print()
    print_table(summarize(all_rows))
    print(f"\ntotal local time {time.perf_counter() - t_start:.2f} s "
          "(llm s/ep = LLM latency, recorded latency when replayed)")
    if not args.no_log:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "a") as f:
            for r in all_rows:
                f.write(json.dumps(r) + "\n")
        print(f"appended {len(all_rows)} rows to {os.path.relpath(args.out, ROOT)}")
    return all_rows


if __name__ == "__main__":
    main()
