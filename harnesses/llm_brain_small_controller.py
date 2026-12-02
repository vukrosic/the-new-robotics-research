"""A slow LLM writes a small fast controller; the controller acts every step.

The LLM writes `def policy(obs): return (vx, vy)` (same sandbox as llm_writes_code). That
controller runs every env step with no LLM in the loop. The LLM is called again to rewrite it:
- every `replan_every` steps (0 = never on a timer), and/or
- when the controller is stuck: env.score() has not risen by `min_progress` for
  `stuck_window` steps (0 = off), or the controller raised an error.
The rewrite prompt shows the current code, why it is being replaced, and recent observations.
At most `max_calls` LLM calls per episode, the first one included.

Unlike llm_writes_code, the LLM sees each evaluation episode live, so every episode costs at
least one call. With the thinking clock on (think_steps or world_hz), new code takes effect
some steps after the call, and the old controller keeps running meanwhile.
"""
import signal

from .base import Harness, ThinkClock, make_row, run_episode
from .llm_writes_code import extract_code, load_policy

SYSTEM = ("You are a robotics engineer. You write short, correct Python control code. "
          "Reply with one ```python code block and nothing else.")

RULES = ("Rules: define `policy(obs)` returning a tuple (vx, vy). Only `math` and `numpy` (as np) "
         "can be used; no other imports, files or printing. Module-level variables may hold "
         "state; they start fresh whenever new code is loaded. Each call must run in well under 1 ms.")


class _StepTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _StepTimeout("controller took longer than 0.5 s for one step")


class LLMBrainSmallController(Harness):
    name = "llm_brain_small_controller"
    needs_llm = True

    def __init__(self, replan_every: int = 0, stuck_window: int = 40, min_progress: float = 0.01,
                 max_calls: int = 6, history: int = 6, think_steps: int = 0,
                 world_hz: float = None, tell_delay: bool = False):
        self.replan_every = replan_every
        self.stuck_window = stuck_window
        self.min_progress = min_progress
        self.max_calls = max_calls
        self.history = history
        self.clock = ThinkClock(think_steps, world_hz)
        self.tell_delay = tell_delay

    def tag_parts(self):
        parts = []
        if self.replan_every:
            parts.append(f"replan_every={self.replan_every}")
        if self.stuck_window != 40:
            parts.append(f"stuck_window={self.stuck_window}")
        if self.max_calls != 6:
            parts.append(f"max_calls={self.max_calls}")
        parts += self.clock.tag_parts()
        if self.tell_delay:
            parts.append("tell_delay")
        return parts

    def _timing(self, expected):
        if self.tell_delay and self.clock.on:
            return ["", self.clock.prompt_line(expected)]
        return []

    def _when(self):
        how = []
        if self.replan_every:
            how.append(f"every {self.replan_every} steps")
        if self.stuck_window:
            how.append(f"when the task score has not improved for {self.stuck_window} steps")
        how.append("when the controller raises an error")
        return ", ".join(how)

    def first_prompt(self, env, obs, expected):
        return "\n".join([
            env.describe(), "",
            "Write a small controller `policy(obs)` that runs every step. You may be asked to "
            f"rewrite it during the episode: {self._when()}.",
            *self._timing(expected),
            "",
            f"Current observation: {env.obs_to_text(obs)}", "",
            RULES, "Reply with only the code in one ```python block.",
        ])

    def replan_prompt(self, env, obs, code, reason, trace, expected):
        lines = [
            env.describe(), "",
            "Your controller is running:", "```python", code, "```", "",
            f"It is being replaced because: {reason}.",
        ]
        if trace:
            lines += ["", "Recent observations (oldest first):"] + [f"- {o}" for o in trace]
        lines += self._timing(expected)
        lines += ["", f"Current observation: {env.obs_to_text(obs)}", "",
                  "Write a new controller for the rest of the episode. " + RULES,
                  "Reply with only the code in one ```python block."]
        return "\n".join(lines)

    def run(self, env, seeds, backend=None):
        rows = []
        for s in seeds:
            rows.append(self._episode(env, s, backend))
        return rows

    def _episode(self, env, seed, backend):
        st = {"calls": 0, "tin": 0, "tout": 0, "usd": 0.0, "lat": 0.0, "t": 0,
              "code": None, "ctrl": None, "pending": None, "best": -1.0, "best_t": 0,
              "last_call": 0, "trace": [], "reasons": [], "errors": 0, "delays": [],
              "expected": self.clock.think_steps, "action": (0.0, 0.0), "reason": None}

        def call(obs, reason):
            if reason is None:
                prompt = self.first_prompt(env, obs, st["expected"])
            else:
                prompt = self.replan_prompt(env, obs, st["code"], reason,
                                            st["trace"][-self.history:], st["expected"])
            r = backend.complete(prompt, SYSTEM)
            st["calls"] += 1
            st["tin"] += r.tokens_in
            st["tout"] += r.tokens_out
            st["usd"] += r.usd
            st["lat"] += r.latency_s
            st["reasons"].append(reason or "start")
            code = extract_code(r.text)
            d = self.clock.delay(r.latency_s)
            st["delays"].append(d)
            st["expected"] = d
            st["last_call"] = st["t"]
            if d == 0:
                install(code)
            else:
                st["pending"] = (st["t"] + d, code)

        def install(code):
            st["code"] = code
            try:
                st["ctrl"] = load_policy(code)
            except Exception as e:
                st["ctrl"] = None
                st["errors"] += 1
                st["reason"] = f"the code did not load ({type(e).__name__}: {str(e)[:120]})"
            # progress is measured from when the new code starts
            st["best"], st["best_t"] = float(env.score()), st["t"]

        def policy(obs):
            t = st["t"]
            if st["pending"] and t >= st["pending"][0]:
                install(st["pending"][1])
                st["pending"] = None
            if t == 0:
                call(obs, None)
            elif st["pending"] is None and st["calls"] < self.max_calls:
                reason = st["reason"]
                sc = float(env.score())
                if sc > st["best"] + self.min_progress:
                    st["best"], st["best_t"] = sc, t
                if reason is None and self.stuck_window and t - st["best_t"] >= self.stuck_window:
                    reason = f"the task score has not improved for {t - st['best_t']} steps (score {sc:.2f})"
                if reason is None and self.replan_every and t - st["last_call"] >= self.replan_every:
                    reason = f"scheduled update after {t - st['last_call']} steps (score {sc:.2f})"
                if reason is not None:
                    st["reason"] = None
                    call(obs, reason)
            if t % 10 == 0:
                st["trace"].append(env.obs_to_text(obs))
            st["t"] += 1
            if st["ctrl"] is None:
                return st["action"]
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, 0.5)
            try:
                st["action"] = st["ctrl"](dict(obs))
            except Exception as e:  # a broken controller stops the robot and asks for a rewrite
                st["errors"] += 1
                st["ctrl"] = None
                st["action"] = (0.0, 0.0)
                st["reason"] = f"the controller raised {type(e).__name__}: {str(e)[:120]}"
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old)
            return st["action"]

        out = run_episode(env, seed, policy)
        extra = {"replan_every": self.replan_every, "stuck_window": self.stuck_window,
                 "max_calls": self.max_calls, "controller_errors": st["errors"],
                 "call_reasons": st["reasons"]}
        if self.clock.on:
            extra.update(think_steps=self.clock.think_steps, world_hz=self.clock.world_hz,
                         tell_delay=self.tell_delay,
                         mean_delay_steps=round(sum(st["delays"]) / len(st["delays"]), 2)
                         if st["delays"] else 0.0)
        return make_row(
            model=backend.model, harness=self.name, env=env.name, seed=seed, outcome=out,
            llm_calls=st["calls"], tokens_in=st["tin"], tokens_out=st["tout"], usd=st["usd"],
            llm_s=st["lat"], backend=backend.name, **extra)
