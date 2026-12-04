# Contributing

Everything here runs on a CPU. You use your own agent and your own account for live LLM runs. The `replay` backend needs no key.

## Add a harness

A harness is one way to control the robot (see the table in [README.md](README.md)).

1. Read [harnesses/README.md](harnesses/README.md) for the interface and copy the closest existing harness.
2. Give it a short name that says what the LLM does, such as `llm_calls_tools`.
3. Check it runs: `python -m harnesses.run --env push --harness <your_harness> --backend replay --episodes 20`. If replay has no transcripts for your harness, run it with a live backend and include the recorded transcripts so others can replay it.
4. Fill in `llm_calls`, `tokens_in` and `tokens_out` from real counts; the comparison between harnesses depends on them.

## Add an environment

1. Read [envs/README.md](envs/README.md) and copy `push` or `moving_target`.
2. Keep one episode short so 20 episodes finish in seconds on a CPU.
3. Add task knobs as arguments (speed, friction, clearance, delay), not as separate environments.
4. Add a `scripted` controller for it, so every env has a baseline that needs no LLM.
5. Show it in a PR with one `scripted` run and one `llm_writes_code` run.

## Add a track

A track is one research question with a result either way.

1. Create `tracks/NN-short-name/` with `QUESTION.md`, `LITERATURE.md`, `IDEAS.md`, `baselines/README.md` and a `run.sh` that prints the main result in a few minutes or less on a CPU.
2. In `QUESTION.md`, write the question, what result would mean what, and what v0 does not measure yet.
3. Compare against the current best methods for that question, listed in `baselines/README.md`, not only against a plain baseline.
4. Add the track to [tracks/README.md](tracks/README.md) and to the AREAS row it would change.

## Submit a code policy (track 1)

1. Pick one cell of the track 1 grid (for example `push` with `n_blocks=4`). Give your own coding agent the task text from `envs.make(name, **options).describe()` and ask for `def policy(obs): return (vx, vy)`. No neural network at inference time.
2. Put the file in `tracks/01-code-once-vs-every-step/submissions/` (create the folder if it is not there yet), named `<agent>-<cell>-<YYYY-MM-DD>.py`.
3. At the top of the file, write in a comment which agent and model wrote it, which cell it is for, and how many tries it took.
4. Include the result rows from running it.

## Add result rows

- Rows come from the runner, not from hand edits. Run your setting and include the new lines it adds to `results/runs.jsonl`.
- Each row has `model`, `harness`, `env`, `seed`, `success`, `score`, `steps`, `wall_s`, `llm_calls`, `tokens_in`, `tokens_out`, `usd`, `backend`.
- Do not remove or edit other people's rows.

## PR rules

- One change per PR: one harness, one env, one track or one batch of results.
- Put the exact command that reproduces your numbers in the PR description.
- Keep it small scale and CPU-only. GPU benchmarks go in `benchmarks/` (planned) as download-and-run scripts, never copied code.
- Never commit API keys or tokens.
- Keep files small: git keeps every version forever, so shrink images before the first commit. GIFs at 320×240 and under 800 KB (`python -m speedruns.make_gif` does this; use `--every 2` if it warns), PNGs under 300 KB, no videos or model weights over 1 MB.
- If your result changes a verdict in [AREAS.md](AREAS.md), edit the row and link the result.
- Add yourself to [CREDITS.md](CREDITS.md) in the same PR.
