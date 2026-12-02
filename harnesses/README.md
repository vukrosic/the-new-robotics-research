# harnesses

A harness decides how a controller talks to an environment. Each one returns one result row per episode.

- `base.py`: the episode loop (`run_episode`) and the result row (`make_row`).
- `scripted.py`: hand-written policies for each env. No LLM. Also the expert for behaviour cloning.
- `llm_every_step.py`: the LLM picks the action every `decide_every` steps (default 20). One call per decision.
- `llm_writes_code.py`: the LLM writes `def policy(obs)` once, gets one rewrite if the design episode fails, then the code runs on every episode with no more calls. The LLM cost sits on the first episode row.
- `llm_brain_small_controller.py`: the LLM writes a controller that runs every step, and rewrites it every `--replan-every` steps and/or when the env score has not risen for `--stuck-window` steps (default 40) or the code crashed. At most `--max-calls` calls per episode (default 6). Rows list `call_reasons`.
- `llm_calls_tools.py`: the LLM replies with one JSON tool call (`move_to`, `hold`, `skill`); the tool drives the robot for up to `--max-tool-steps` steps, then the LLM sees the result and picks the next one. `skill` is the env's hand-written controller standing in for a trained skill; replace it in `SKILLS`. Pick tools with `--tools`.
- Thinking clock (`ThinkClock` in `base.py`), for the three LLM-in-the-loop harnesses: `--think-steps N` makes each answer take effect N steps after the observation it used, with the old action (or old controller) running meanwhile. `--world-hz H` sets N from each call's measured latency (N = latency_s * H). `--tell-delay` adds one prompt line saying how late the answer lands. All off by default.
- `backends.py`: `replay` (recorded transcripts, free), `claude_cli`, `codex_cli`, `command` (any shell command reading the prompt on stdin).
- `run.py`: the command line. Prints a table and appends rows to `results/runs.jsonl`.
- `replays/<harness>__<env>[__<setting>].json`: recorded LLM calls, one file per env setting (e.g. `llm_writes_code__push__n_blocks=4.json`). A replay checks each prompt against the recording, so a changed env or prompt fails loudly instead of giving wrong numbers.

Run: `python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20`.
Record a new transcript: add `--backend claude_cli --model haiku --record`.
`--harness all` runs the three v0 harnesses, which have replays. The two newer harnesses have no replays yet: run them with `claude_cli`, `codex_cli` or `command`, and add `--record` to save free replays for others.
Note: `codex_cli` is implemented but was not tested in v0, and it reports no token counts.

To add a harness: subclass `Harness` in a new file, set `name` and `needs_llm`, implement `run(env, seeds, backend)` returning `make_row(...)` rows, and add it to `ALL_HARNESSES` and `build_harness` in `run.py`. If it has options, give it `tag_parts()` so each setting gets its own replay file.
