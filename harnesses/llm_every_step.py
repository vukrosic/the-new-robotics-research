"""The LLM picks the action itself, every `decide_every` env steps.

Between decisions the last action is held. Each decision costs one LLM call, so the
cost grows with episode length. The reply must be JSON {"vx": .., "vy": ..}; an
unreadable reply becomes (0, 0) and is counted in parse_errors.

Thinking clock (off by default): with think_steps or world_hz set, the answer takes effect
some steps after the observation it was based on, and the old action runs meanwhile (see
base.ThinkClock). tell_delay adds one prompt line that says how late the answer will be.
"""
import json
import re

from .base import Harness, ThinkClock, make_row, run_episode

SYSTEM = ("You are a robot controller. You read a task and the current observation and reply "
          "with exactly one JSON object and nothing else.")


def parse_action(text):
    m = re.search(r"\{[^{}]*\}", text or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return (float(d["vx"]), float(d["vy"]))
    except (ValueError, KeyError, TypeError):
        return None


class LLMEveryStep(Harness):
    name = "llm_every_step"
    needs_llm = True

    def __init__(self, decide_every: int = 20, history: int = 3, think_steps: int = 0,
                 world_hz: float = None, tell_delay: bool = False):
        self.decide_every = decide_every
        self.history = history
        self.clock = ThinkClock(think_steps, world_hz)
        self.tell_delay = tell_delay
        self._expected = self.clock.think_steps

    def tag_parts(self):
        parts = [f"decide_every={self.decide_every}"] if self.decide_every != 20 else []
        parts += self.clock.tag_parts()
        if self.tell_delay:
            parts.append("tell_delay")
        return parts

    def prompt(self, env, obs, past):
        k = self.decide_every
        lines = [
            env.describe(), "",
            f"Control loop: every {k} steps you see the current observation and choose one action. "
            f"That action is repeated for the next {k} steps, so at full speed the robot moves "
            f"{k * env.max_speed:.2f} units before you choose again. Use a smaller speed when you "
            "need to move less than that.",
        ]
        if past:
            lines += ["", "Your recent decisions (oldest first):"]
            for o_txt, a in past[-self.history:]:
                lines.append(f"- obs: {o_txt} -> action {{\"vx\": {a[0]:.4f}, \"vy\": {a[1]:.4f}}}")
        if self.tell_delay and self.clock.on:
            lines += ["", self.clock.prompt_line(self._expected)]
        lines += ["", f"Current observation: {env.obs_to_text(obs)}", "",
                  'Reply with only a JSON object like {"vx": 0.01, "vy": -0.005}.']
        return "\n".join(lines)

    def clock_fields(self, delays):
        if not self.clock.on:
            return {}
        return {"think_steps": self.clock.think_steps, "world_hz": self.clock.world_hz,
                "tell_delay": self.tell_delay,
                "mean_delay_steps": round(sum(delays) / len(delays), 2) if delays else 0.0}

    def run(self, env, seeds, backend=None):
        rows = []
        for s in seeds:
            st = {"calls": 0, "tin": 0, "tout": 0, "usd": 0.0, "lat": 0.0, "bad": 0,
                  "t": 0, "action": (0.0, 0.0), "past": [], "next": 0, "pending": None,
                  "delays": []}

            def policy(obs, st=st):
                t = st["t"]
                if st["pending"] and t >= st["pending"][0]:
                    st["action"] = st["pending"][1]
                    st["pending"] = None
                if st["pending"] is None and t >= st["next"]:
                    r = backend.complete(self.prompt(env, obs, st["past"]), SYSTEM)
                    st["calls"] += 1
                    st["tin"] += r.tokens_in
                    st["tout"] += r.tokens_out
                    st["usd"] += r.usd
                    st["lat"] += r.latency_s
                    a = parse_action(r.text)
                    if a is None:
                        st["bad"] += 1
                        a = (0.0, 0.0)
                    d = self.clock.delay(r.latency_s)
                    st["delays"].append(d)
                    self._expected = d
                    if d == 0:
                        st["action"] = a
                    else:
                        st["pending"] = (t + d, a)
                    st["next"] = t + max(self.decide_every, d)
                    st["past"].append((env.obs_to_text(obs), a))
                st["t"] += 1
                return st["action"]

            out = run_episode(env, s, policy)
            rows.append(make_row(
                model=backend.model, harness=self.name, env=env.name, seed=s, outcome=out,
                llm_calls=st["calls"], tokens_in=st["tin"], tokens_out=st["tout"],
                usd=st["usd"], llm_s=st["lat"], backend=backend.name,
                decide_every=self.decide_every, parse_errors=st["bad"],
                **self.clock_fields(st["delays"])))
        return rows
