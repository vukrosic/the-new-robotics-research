"""Rerun a method on a task from scratch, then evaluate it. The rerun is the result.

python -m speedruns.rerun --task reach --method opus-program [--seeds 100] [--clock real|paused] [--effort low]

A method is speedruns/methods/<name>/method.py with
  META = {"tags": [...], "llms": [...]}
  def run(task, workdir, llm): writes workdir/policy.py (and any files it needs)
llm(prompt, system="", model="opus") -> str. Every call is logged with its price.

Measured:
  time     wall-clock of run() (task received -> policy frozen)
  price    $ of all LLM calls (setup + evaluation), as reported by the claude CLI
  compute  CPU seconds of this process and its children, minus the LLM CLI processes
"""
import argparse
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harnesses.backends import ClaudeCLIBackend  # noqa: E402
from speedruns.common import evaluate, load_task, write_task_env  # noqa: E402


def cpu_s():
    a = resource.getrusage(resource.RUSAGE_SELF)
    b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


class LoggedLLM:
    def __init__(self, path, effort=None):
        self.path = path
        self.effort = effort  # default for calls that do not set one (claude CLI --effort)
        self.calls = 0
        self.usd = 0.0
        self.tokens_in = self.tokens_out = 0
        self.llm_cpu = 0.0
        self.models = set()
        self.phase = "setup"
        self.usd_by_phase = {"setup": 0.0, "eval": 0.0}

    def __call__(self, prompt, system="", model="opus", timeout=600, effort=None):
        effort = effort or self.effort
        b = ClaudeCLIBackend(model, timeout=timeout, effort=effort)
        c0 = cpu_s()
        r = b.complete(prompt, system)
        self.llm_cpu += cpu_s() - c0
        self.calls += 1
        self.usd += r.usd
        self.usd_by_phase[self.phase] += r.usd
        self.tokens_in += r.tokens_in
        self.tokens_out += r.tokens_out
        self.models.add(b.model)
        with open(self.path, "a") as f:
            f.write(json.dumps({"phase": self.phase, "model": b.model, "system": system, "prompt": prompt,
                                "effort": effort, "reply": r.text, "usd": r.usd, "latency_s": round(r.latency_s, 2),
                                "tokens_in": r.tokens_in, "tokens_out": r.tokens_out}) + "\n")
        return r.text


def hardware():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip() or platform.processor()
    except Exception:
        return platform.processor() or platform.machine()


def load_method(name):
    path = os.path.join(ROOT, "speedruns", "methods", name, "method.py")
    spec = importlib.util.spec_from_file_location(f"method_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seeds", type=int, default=100, help="eval seeds; below 100 the run is not a record")
    ap.add_argument("--clock", default="real", choices=["real", "paused"])
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "max", "default"],
                    help="claude CLI --effort for LLM calls that do not set their own; default = the CLI's own default")
    a = ap.parse_args()

    task = load_task(a.task)
    method = load_method(a.method)
    stamp = time.strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = os.path.join(ROOT, "speedruns", "runs", task.NAME, a.method, stamp)
    work = os.path.join(run_dir, "work")
    os.makedirs(work)
    if getattr(task, "TASK_ENV_FILE", False):
        write_task_env(task, work)
    llm = LoggedLLM(os.path.join(run_dir, "transcripts.jsonl"), effort=None if a.effort == "default" else a.effort)

    c0, t0 = cpu_s(), time.perf_counter()
    err = None
    try:
        method.run(task, work, llm)
    except Exception as e:  # a failed method is still a result
        err = f"{type(e).__name__}: {e}"
    setup_s = time.perf_counter() - t0
    compute = cpu_s() - c0 - llm.llm_cpu

    llm.phase = "eval"
    res = {"score": 0.0, "successes": 0, "episodes": 0}
    if err is None and os.path.exists(os.path.join(work, "policy.py")):
        cwd = os.getcwd()
        os.chdir(work)
        try:
            res = evaluate(task, work, task.EVAL_SEEDS[:a.seeds], llm=llm, clock=a.clock)
            # hidden surprises (General table): 25 eval seeds per variant, same policy, not re-set-up
            variants = task.surprise_variants() if hasattr(task, "surprise_variants") else []
            if variants:
                sur = {v: evaluate(task, work, task.EVAL_SEEDS[:25], llm=llm, clock=a.clock,
                                   env_kw={"variant": v}, reuse=True)["score"] for v in variants}
                res["surprise_score"] = round(sum(sur.values()) / len(sur), 4)
                # per-variant scores name the hidden variants, so they stay in speedruns/hidden/ (not public)
                hid = os.path.join(ROOT, "speedruns", "hidden", "results", task.NAME, a.method)
                os.makedirs(hid, exist_ok=True)
                with open(os.path.join(hid, stamp + ".json"), "w") as f:
                    json.dump(sur, f, indent=1)
        except Exception as e:
            err = f"eval {type(e).__name__}: {e}"
        finally:
            os.chdir(cwd)
    elif err is None:
        err = "no policy.py written"

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "?"
    out = {
        "task": task.NAME, "task_version": getattr(task, "VERSION", 1), "method": a.method, "date": stamp,
        "record_eligible": a.seeds >= 100 and a.clock == "real" and err is None,
        **res,
        # loading policy.py and its setup(llm) at eval time count as time too
        "time_s": round(setup_s + res.get("policy_setup_s", 0.0), 1),
        "price_usd": round(llm.usd, 4),
        "price_setup_usd": round(llm.usd_by_phase["setup"], 4),
        "price_eval_usd": round(llm.usd_by_phase["eval"], 4),
        "compute_cpu_s": round(compute, 1),
        "llm_calls": llm.calls, "tokens_in": llm.tokens_in, "tokens_out": llm.tokens_out,
        "llms": sorted(llm.models) or ["none"],
        "effort": a.effort if llm.calls else None,
        "tags": getattr(method, "META", {}).get("tags", []),
        "hardware": hardware(),
        "commit": commit, "error": err,
        "command": f"python -m speedruns.rerun --task {a.task} --method {a.method}"
                   + (f" --seeds {a.seeds}" if a.seeds != 100 else "")
                   + (f" --clock {a.clock}" if a.clock != "real" else "")
                   + (f" --effort {a.effort}" if a.effort != "low" else ""),
    }
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
