"""LLM backends. Each backend has complete(prompt, system) -> Reply.

- replay:     reads a recorded transcript (harnesses/replays/<harness>__<env>.json) by call index.
              The prompt must match the recorded prompt exactly, so a replay can never silently
              answer a different question. No API key or network needed.
- claude_cli: `claude -p --model <m> --output-format json`, prompt on stdin, run from an empty
              temp dir with tools, skills and MCP servers off so no project context loads.
- codex_cli:  `codex exec`, prompt on stdin, last message read from a temp file. Token counts
              and cost are not reported by this path (recorded as 0).
- command:    any shell command that reads the prompt on stdin and prints the reply.

RecordingBackend wraps a live backend and writes every call to a replay file.
"""
import json
import os
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass

from .base import BackendError

REPLAY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replays")


@dataclass
class Reply:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    latency_s: float = 0.0


class Backend:
    name = "base"
    model = "unknown"

    def complete(self, prompt: str, system: str = "") -> Reply:
        raise NotImplementedError


def replay_path(harness: str, env: str, tag: str = "") -> str:
    """harnesses/replays/<harness>__<env>[__<setting>].json, e.g. llm_writes_code__push__n_blocks=4.json"""
    return os.path.join(REPLAY_DIR, f"{harness}__{env}" + (f"__{tag}" if tag else "") + ".json")


class ReplayBackend(Backend):
    name = "replay"

    def __init__(self, harness: str, env: str, path: str = None, tag: str = ""):
        self.path = path or replay_path(harness, env, tag)
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"no replay file {self.path}; record one with --backend claude_cli --record")
        with open(self.path) as f:
            data = json.load(f)
        self.model = data["model"]
        self.recorded_backend = data.get("backend", "?")
        self.calls = data["calls"]
        self.i = 0

    def complete(self, prompt: str, system: str = "") -> Reply:
        if self.i >= len(self.calls):
            raise BackendError(
                f"replay {os.path.basename(self.path)} has only {len(self.calls)} calls; "
                "run fewer episodes or record a longer transcript")
        c = self.calls[self.i]
        if c["prompt"] != prompt or c.get("system", "") != system:
            raise BackendError(
                f"replay {os.path.basename(self.path)} call {self.i}: prompt differs from the "
                "recorded one (code, env or seed changed). Re-record the transcript.")
        self.i += 1
        return Reply(c["reply"], c["tokens_in"], c["tokens_out"], c["usd"], c["latency_s"])


class ClaudeCLIBackend(Backend):
    name = "claude_cli"

    def __init__(self, model: str = "haiku", timeout: float = 180, effort: str = None):
        self.model = model
        self.timeout = timeout
        self.effort = effort  # claude CLI --effort (low, medium, high, ...); None = CLI default

    def complete(self, prompt: str, system: str = "") -> Reply:
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "json",
               "--tools", "", "--disable-slash-commands", "--no-session-persistence",
               "--strict-mcp-config"]
        if self.effort:
            cmd += ["--effort", self.effort]
        if system:
            cmd += ["--system-prompt", system]
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as cwd:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                               cwd=cwd, timeout=self.timeout)
        dt = time.perf_counter() - t0
        if p.returncode != 0:
            raise BackendError(f"claude CLI failed ({p.returncode}): {p.stderr[-500:] or p.stdout[-500:]}")
        out = json.loads(p.stdout)
        if out.get("is_error"):
            raise BackendError(f"claude CLI error: {str(out)[:500]}")
        u = out.get("usage", {})
        tin = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)
               + u.get("cache_read_input_tokens", 0))
        models = list(out.get("modelUsage", {}).keys())
        if models:
            self.model = models[0]  # resolved model id, e.g. claude-haiku-5-5
        return Reply(out.get("result", ""), tin, u.get("output_tokens", 0),
                     float(out.get("total_cost_usd", 0.0)), dt)


class CodexCLIBackend(Backend):
    name = "codex_cli"

    def __init__(self, model: str = None, timeout: float = 300):
        self.model = model or "codex-default"
        self._model_flag = model
        self.timeout = timeout

    def complete(self, prompt: str, system: str = "") -> Reply:
        full = (system + "\n\n" + prompt) if system else prompt
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory() as cwd:
            last = os.path.join(cwd, "last.txt")
            cmd = ["codex", "exec", "--skip-git-repo-check", "--output-last-message", last]
            if self._model_flag:
                cmd += ["-m", self._model_flag]
            cmd += ["-"]
            p = subprocess.run(cmd, input=full, capture_output=True, text=True,
                               cwd=cwd, timeout=self.timeout)
            if p.returncode != 0:
                raise BackendError(f"codex exec failed ({p.returncode}): {p.stderr[-500:]}")
            text = open(last).read() if os.path.exists(last) else p.stdout
        return Reply(text, 0, 0, 0.0, time.perf_counter() - t0)


class CommandBackend(Backend):
    name = "command"

    def __init__(self, command: str, model: str = "command", timeout: float = 300):
        self.command = command
        self.model = model
        self.timeout = timeout

    def complete(self, prompt: str, system: str = "") -> Reply:
        full = (system + "\n\n" + prompt) if system else prompt
        t0 = time.perf_counter()
        p = subprocess.run(self.command, shell=True, input=full, capture_output=True,
                           text=True, timeout=self.timeout)
        if p.returncode != 0:
            raise BackendError(f"command failed ({p.returncode}): {p.stderr[-500:]}")
        return Reply(p.stdout.strip(), 0, 0, 0.0, time.perf_counter() - t0)


class RecordingBackend(Backend):
    """Wraps a live backend and saves every call so the run can be replayed for free."""

    def __init__(self, inner: Backend, harness: str, env: str, tag: str = ""):
        self.inner = inner
        self.name = inner.name
        self.harness, self.env, self.tag = harness, env, tag
        self.calls = []

    @property
    def model(self):
        return self.inner.model

    def complete(self, prompt: str, system: str = "") -> Reply:
        r = self.inner.complete(prompt, system)
        self.calls.append({"i": len(self.calls), "system": system, "prompt": prompt,
                           "reply": r.text, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out,
                           "usd": r.usd, "latency_s": round(r.latency_s, 3)})
        return r

    def save(self, path: str = None):
        path = path or replay_path(self.harness, self.env, self.tag)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "model": self.inner.model, "backend": self.inner.name,
            "harness": self.harness, "env": self.env, "setting": self.tag,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "total_usd": round(sum(c["usd"] for c in self.calls), 6),
            "calls": self.calls,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=1)
        return path


def make_backend(name: str, harness: str, env: str, model: str = "haiku", command: str = None,
                 tag: str = ""):
    if name == "replay":
        return ReplayBackend(harness, env, tag=tag)
    if name == "claude_cli":
        return ClaudeCLIBackend(model)
    if name == "codex_cli":
        return CodexCLIBackend(None if model == "haiku" else model)
    if name == "command":
        if not command:
            raise ValueError("--backend command needs --command '<shell command>'")
        return CommandBackend(command, model=shlex.split(command)[0])
    raise ValueError(f"unknown backend {name!r}")
