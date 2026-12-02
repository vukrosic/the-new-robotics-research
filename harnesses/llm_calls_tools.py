"""The LLM plans and calls tools; each tool drives the robot for some steps.

Each LLM call returns one JSON tool call: {"tool": name, "args": {...}, "steps": n}. The tool
runs for up to n steps (capped at `max_tool_steps`), or until it finishes or the episode ends.
Then the LLM sees the result and picks the next tool. At most `max_calls` calls per episode;
after that the last tool keeps running.

Tools (pick a subset with tools="move_to,hold,skill"):
- move_to {x, y}: drive the robot to a point at full speed and stop there (needs robot_x/robot_y
  in the observation).
- hold {vx, vy}: keep one velocity.
- skill {}: hand control to the env's trained-skill stand-in for n steps. In v0 the stand-in is
  the hand-written controller from scripted.py, so this measures what an LLM adds on top of a
  good skill (question 10). Swap in a trained policy by putting it in SKILLS.

An unreadable reply or unknown tool holds (0, 0) for 10 steps and counts as a parse error.
"""
import json
import math
import re

from .base import Harness, ThinkClock, make_row, run_episode
from .scripted import POLICIES

SYSTEM = ("You are a robot task planner. You read a task, the tools and the current "
          "observation, and reply with exactly one JSON object and nothing else.")

TOOL_TEXT = {
    "move_to": 'move_to: {"tool": "move_to", "args": {"x": 0.4, "y": 0.6}, "steps": 30} drives the '
               "robot straight to (x, y) at full speed and stops there.",
    "hold": 'hold: {"tool": "hold", "args": {"vx": 0.01, "vy": 0.0}, "steps": 20} keeps one velocity.',
    "skill": 'skill: {"tool": "skill", "args": {}, "steps": 50} hands control to a trained '
             "controller for this task for that many steps. It is good but can fail in hard settings.",
}

# name -> policy(obs) -> (vx, vy); the trained-skill stand-in per env
SKILLS = dict(POLICIES)


def parse_call(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return {"tool": str(d["tool"]), "args": dict(d.get("args") or {}),
                "steps": int(d.get("steps", 20))}
    except (ValueError, KeyError, TypeError):
        return None


class LLMCallsTools(Harness):
    name = "llm_calls_tools"
    needs_llm = True

    def __init__(self, tools: str = "move_to,hold,skill", max_tool_steps: int = 50,
                 max_calls: int = 20, history: int = 5, think_steps: int = 0,
                 world_hz: float = None, tell_delay: bool = False):
        self.tools = [t.strip() for t in tools.split(",") if t.strip()]
        bad = [t for t in self.tools if t not in TOOL_TEXT]
        if bad:
            raise ValueError(f"unknown tools {bad}; choose from {list(TOOL_TEXT)}")
        self.max_tool_steps = max_tool_steps
        self.max_calls = max_calls
        self.history = history
        self.clock = ThinkClock(think_steps, world_hz)
        self.tell_delay = tell_delay

    def tag_parts(self):
        parts = []
        if self.tools != ["move_to", "hold", "skill"]:
            parts.append("tools=" + "+".join(self.tools))
        if self.max_tool_steps != 50:
            parts.append(f"max_tool_steps={self.max_tool_steps}")
        if self.max_calls != 20:
            parts.append(f"max_calls={self.max_calls}")
        parts += self.clock.tag_parts()
        if self.tell_delay:
            parts.append("tell_delay")
        return parts

    def available(self, env, obs):
        out = []
        for t in self.tools:
            if t == "move_to" and not ("robot_x" in obs and "robot_y" in obs):
                continue
            if t == "skill" and env.name not in SKILLS:
                continue
            out.append(t)
        return out

    def prompt(self, env, obs, tools, past, expected):
        lines = [env.describe(), "", "Tools (call exactly one per reply):"]
        lines += [f"- {TOOL_TEXT[t]}" for t in tools]
        lines += [f"Each call runs for at most {self.max_tool_steps} steps, then you choose again. "
                  f"You have {self.max_calls} calls per episode."]
        if past:
            lines += ["", "Your recent tool calls (oldest first):"]
            for p in past[-self.history:]:
                lines.append(f"- {p}")
        if self.tell_delay and self.clock.on:
            lines += ["", self.clock.prompt_line(expected)]
        lines += ["", f"Current observation: {env.obs_to_text(obs)}", "",
                  "Reply with only the JSON tool call."]
        return "\n".join(lines)

    def make_tool(self, env, call):
        """Return (step_fn(obs) -> action or None when finished, steps)."""
        n = max(1, min(int(call["steps"]), self.max_tool_steps))
        name, a = call["tool"], call["args"]
        vmax = env.max_speed
        if name == "move_to":
            x, y = float(a["x"]), float(a["y"])

            def step(obs):
                dx, dy = x - obs["robot_x"], y - obs["robot_y"]
                dist = math.hypot(dx, dy)
                if dist < 1e-3:
                    return None
                s = min(vmax, dist) / dist
                return (dx * s, dy * s)
            return step, n
        if name == "hold":
            v = (float(a.get("vx", 0.0)), float(a.get("vy", 0.0)))
            return (lambda obs: v), n
        if name == "skill":
            pol = SKILLS[env.name]
            return (lambda obs: pol(dict(obs))), n
        raise KeyError(name)

    def run(self, env, seeds, backend=None):
        return [self._episode(env, s, backend) for s in seeds]

    def _episode(self, env, seed, backend):
        st = {"calls": 0, "tin": 0, "tout": 0, "usd": 0.0, "lat": 0.0, "bad": 0, "t": 0,
              "tool": None, "left": 0, "label": "", "start_score": 0.0, "pending": None,
              "past": [], "uses": {}, "delays": [], "expected": self.clock.think_steps,
              "action": (0.0, 0.0)}

        def finish(obs):
            if st["label"]:
                st["past"].append(f"{st['label']} -> score {st['start_score']:.2f} to "
                                  f"{float(env.score()):.2f}; then {env.obs_to_text(obs)}")
            st["tool"], st["label"] = None, ""

        def start(call, obs):
            try:
                if call is None or call["tool"] not in self.available(env, obs):
                    raise KeyError
                st["tool"], st["left"] = self.make_tool(env, call)
                st["label"] = json.dumps(call)
                st["uses"][call["tool"]] = st["uses"].get(call["tool"], 0) + 1
            except (KeyError, ValueError, TypeError):
                st["bad"] += 1
                st["tool"], st["left"] = (lambda o: (0.0, 0.0)), 10
                st["label"] = "unreadable reply -> hold (0, 0) for 10 steps"
            st["start_score"] = float(env.score())

        def ask(obs):
            tools = self.available(env, obs)
            r = backend.complete(self.prompt(env, obs, tools, st["past"], st["expected"]), SYSTEM)
            st["calls"] += 1
            st["tin"] += r.tokens_in
            st["tout"] += r.tokens_out
            st["usd"] += r.usd
            st["lat"] += r.latency_s
            call = parse_call(r.text)
            d = self.clock.delay(r.latency_s)
            st["delays"].append(d)
            st["expected"] = d
            if d == 0:
                start(call, obs)
            else:
                st["pending"] = (st["t"] + d, call)

        def policy(obs):
            if st["pending"] and st["t"] >= st["pending"][0]:
                start(st["pending"][1], obs)
                st["pending"] = None
            if st["tool"] is not None and st["left"] <= 0:
                if st["calls"] < self.max_calls:
                    finish(obs)
                else:
                    st["left"] = 10 ** 9  # out of calls: the last tool keeps running
            if st["tool"] is None and st["pending"] is None:
                ask(obs)
            st["t"] += 1
            if st["tool"] is None:  # waiting for an answer: keep the last action
                return st["action"]
            a = st["tool"](obs)
            if a is None:  # tool finished early (move_to reached its point)
                st["left"] = 0
                a = (0.0, 0.0)
            else:
                st["left"] -= 1
            st["action"] = a
            return a

        out = run_episode(env, seed, policy)
        extra = {"tools": "+".join(self.tools), "tool_uses": st["uses"], "parse_errors": st["bad"],
                 "max_calls": self.max_calls}
        if self.clock.on:
            extra.update(think_steps=self.clock.think_steps, world_hz=self.clock.world_hz,
                         tell_delay=self.tell_delay,
                         mean_delay_steps=round(sum(st["delays"]) / len(st["delays"]), 2)
                         if st["delays"] else 0.0)
        return make_row(
            model=backend.model, harness=self.name, env=env.name, seed=seed, outcome=out,
            llm_calls=st["calls"], tokens_in=st["tin"], tokens_out=st["tout"], usd=st["usd"],
            llm_s=st["lat"], backend=backend.name, **extra)
