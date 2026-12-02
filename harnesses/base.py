"""Shared pieces for harnesses: the episode loop and the result row."""
import time


class BackendError(RuntimeError):
    """An LLM backend failed (CLI error, replay mismatch). Never counted as a policy failure."""


def run_episode(env, seed, policy, on_step=None):
    """Run one episode with policy(obs) -> (vx, vy). Returns a dict of outcome fields.

    If the policy raises, the episode stops and counts as a failure (error is recorded).
    """
    obs = env.reset(seed)
    t0 = time.perf_counter()
    steps, error = 0, None
    done = False
    while not done:
        try:
            action = policy(obs)
        except BackendError:
            raise
        except Exception as e:  # policy bug: stop the episode
            error = f"{type(e).__name__}: {e}"[:300]
            break
        obs, done, info = env.step(action)
        steps += 1
        if on_step:
            on_step(obs, done, info)
    return {
        "success": bool(env.success()) if error is None else False,
        "score": float(env.score()) if error is None else 0.0,
        "steps": steps,
        "compute_s": time.perf_counter() - t0,
        "error": error,
    }


def make_row(*, model, harness, env, seed, outcome, llm_calls=0, tokens_in=0, tokens_out=0,
             usd=0.0, llm_s=0.0, backend="none", **extra):
    row = {
        "model": model, "harness": harness, "env": env, "seed": seed,
        "success": outcome["success"], "score": round(outcome["score"], 4),
        "steps": outcome["steps"],
        # wall_s = local compute + LLM latency (recorded latency when replayed)
        "wall_s": round(outcome["compute_s"] + llm_s, 4),
        "llm_s": round(llm_s, 3),
        "llm_calls": llm_calls, "tokens_in": tokens_in, "tokens_out": tokens_out,
        "usd": round(usd, 6), "backend": backend,
    }
    if outcome.get("error"):
        row["error"] = outcome["error"]
    row.update(extra)
    return row


class Harness:
    """A harness turns (env, seeds, backend) into one result row per episode."""
    name = "base"
    needs_llm = False

    def run(self, env, seeds, backend=None):
        raise NotImplementedError
