# harnesses

A harness decides how a controller talks to an environment. Each one returns one result row per episode.

- `base.py`: the episode loop (`run_episode`) and the result row (`make_row`).
- `scripted.py`: hand-written policies for each env. No LLM. Also the expert for behaviour cloning.
- `llm_every_step.py`: the LLM picks the action every `decide_every` steps (default 20). One call per decision.
- `llm_writes_code.py`: the LLM writes `def policy(obs)` once, gets one rewrite if the design episode fails, then the code runs on every episode with no more calls. The LLM cost sits on the first episode row.
- `backends.py`: `replay` (recorded transcripts, free), `claude_cli`, `codex_cli`, `command` (any shell command reading the prompt on stdin).
- `run.py`: the command line. Prints a table and appends rows to `results/runs.jsonl`.
- `replays/<harness>__<env>[__<setting>].json`: recorded LLM calls, one file per env setting (e.g. `llm_writes_code__push__n_blocks=4.json`). A replay checks each prompt against the recording, so a changed env or prompt fails loudly instead of giving wrong numbers.

Run: `python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20`.
Record a new transcript: add `--backend claude_cli --model haiku --record`.
Note: `codex_cli` is implemented but was not tested in v0, and it reports no token counts.

To add a harness: subclass `Harness` in a new file, set `name` and `needs_llm`, implement `run(env, seeds, backend)` returning `make_row(...)` rows, and add it to `HARNESSES` and `build_harness` in `run.py`.
