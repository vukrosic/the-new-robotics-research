# Tutorial 01: run your first harness

Time: about 15 minutes. You need Python and a CPU. Steps 1-3 need no API key.

## 1. Run the demo

```bash
pip install -r requirements.txt
bash demo.sh
```

The demo runs three harnesses on two environments:

- `scripted`: a hand-written controller. No LLM.
- `llm_every_step`: the LLM looks at the state and picks the next move, every `decide_every` steps.
- `llm_writes_code`: the LLM writes a Python policy once; the code then runs on its own.

Environments:

- `push`: push a block to a goal.
- `moving_target`: the goal moves, so the policy has to keep up.

The demo uses the `replay` backend. It plays back recorded Claude Haiku transcripts, so the LLM answers are real but no model is called.

## 2. Read the table

The demo prints one line per harness and environment. Read these columns first:

- **success**: share of episodes that reached the goal.
- **llm_calls**: how many times the LLM was asked. `llm_writes_code` asks once or a few times per run; `llm_every_step` asks many times per episode.
- **tokens_in / tokens_out**: how much text went to and from the LLM.
- **wall_s**: local compute plus LLM time. With `replay`, the LLM time is the latency recorded when the transcript was made, so the number shows what a live run would cost in time.

Questions to ask yourself:
- Does the harness that calls the LLM most also win most?
- Does `moving_target` hurt `llm_every_step` more than `llm_writes_code`?

## 3. Run one setting yourself

```bash
python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20
python -m harnesses.run --env moving_target --harness llm_every_step --backend replay --episodes 2
```

## 4. Use a live LLM with your own account

Switch the backend. You need the matching CLI installed and signed in with your own account.

```bash
python -m harnesses.run --env push --harness llm_writes_code --backend claude_cli --episodes 20
python -m harnesses.run --env push --harness llm_writes_code --backend codex_cli --episodes 20
```

The `command` backend runs any CLI that reads the prompt on stdin and prints the answer. Use it for any other model. [harnesses/README.md](../harnesses/README.md) shows how to pass the command.

Start with `llm_writes_code`: it makes few LLM calls per run. `llm_every_step` makes many calls per episode, so try it with fewer episodes first.

## 5. Change `decide_every`

`llm_every_step` asks the LLM once every `decide_every` steps and repeats the last move in between. Run `python -m harnesses.run --help` to see the flag.

Try a small value and a large value on `moving_target`:
- Small: more LLM calls, fresher decisions, more time.
- Large: fewer calls, but the target moves away between decisions.

This is the latency question of track 2 in its simplest form.

## 6. Look at results/runs.jsonl

Every episode adds one JSON row:

```bash
tail -n 3 results/runs.jsonl
```

Fields: `model`, `harness`, `env`, `seed`, `success`, `score`, `steps`, `wall_s`, `llm_calls`, `tokens_in`, `tokens_out`, `usd`, `backend`. A row may also have `error` if the policy crashed; that episode counts as a failure.

A quick summary per harness:

```bash
python -c "
import json, collections
d = collections.defaultdict(list)
for line in open('results/runs.jsonl'):
    r = json.loads(line)
    d[(r['env'], r['harness'], r['backend'])].append(r['success'])
for k, v in sorted(d.items()):
    print(k, f'{sum(v)}/{len(v)}')
"
```

## Next

- Pick an open question in [IDEAS.md](../IDEAS.md).
- Run track 1: `bash tracks/01-code-once-vs-every-step/run.sh`.
- Run the behaviour-cloning baseline for question 12: `bash tracks/12-llm-vs-standard-training/baseline/run.sh`.
