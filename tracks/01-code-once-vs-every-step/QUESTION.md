# Track 1: code once vs every step

## Question

When does code written once stop working, so the LLM must decide every step?

Code written once costs one or two LLM calls and then runs for free. An LLM that decides every step pays for every decision but can react to what it sees. This track makes the task harder one knob at a time and looks for the first setting where the code falls behind.

## What v0 measures

Seven cells, from easy to hard:

| Cell | Env and options |
|---|---|
| push, 1 block | `push` |
| push, 2 blocks | `push`, `n_blocks=2` |
| push, 4 blocks | `push`, `n_blocks=4` |
| push, knocked at step 100 | `push`, `knock_at=100` (the block jumps to a random spot once; success is judged at step 200) |
| target still | `moving_target`, `target_speed=0` |
| target speed 0.5 | `moving_target`, `target_speed=0.5` (times the robot's max speed) |
| target speed 1.0 | `moving_target`, `target_speed=1.0` |

In each cell:

- `scripted`: a hand-written controller, 20 episodes. It shows the cell can be solved.
- `llm_writes_code`: the LLM writes `policy(obs)` once, gets one rewrite if its design episode fails, then the code runs on 20 episodes.
- `llm_every_step`: the LLM picks the action every 20 steps, 2 episodes.

The model is Haiku through the `claude` CLI. All calls are recorded in `harnesses/replays/`, so the track replays for free.

Run it:

```bash
bash tracks/01-code-once-vs-every-step/run.sh
```

It prints success, LLM calls per success and dollars per success for each cell and way, then one line: the first cell where code once falls below every step. Rows go to `results/sweep.jsonl`.

## v0 result

Haiku, recorded on 2026-12-02. Success rate (episodes):

| Cell | scripted (20) | code once (20) | every step (2) |
|---|---|---|---|
| push, 1 block | 100% | 100% (1 call) | 100% (15 calls) |
| push, 2 blocks | 100% | 100% (2 calls) | 0% (20 calls) |
| push, 4 blocks | 100% | 35% (2 calls) | 0% (20 calls) |
| push, knocked at step 100 | 100% | 100% (1 call) | 0% (20 calls) |
| target still | 100% | 100% (1 call) | not run (call budget) |
| target speed 0.5 | 100% | 100% (1 call) | 100% (20 calls) |
| target speed 1.0 | 100% | 100% (1 call) | 0% (20 calls) |

Answer for v0: in none of the 6 compared cells did code written once fall below every-step decisions. Code once broke first on push with 4 blocks (35%), but every step got 0% there too. Every step only matched code on the two easiest cells it ran.

Limits: every step had 2 episodes per cell and one decision per 20 steps, so its numbers are coarse. A cell where code beats every step at 1 decision per 20 steps might flip at 1 decision per step.

## What each result would mean

- **Code falls behind at an easy cell:** the LLM has to stay in the loop for most real tasks, and its speed and cost become the limit.
- **Code falls behind only at hard cells:** write code once by default, and call the LLM again only when the code gets stuck.
- **Code never falls behind in the grid:** the grid is not hard enough yet. Add harder cells (see [IDEAS.md](IDEAS.md)).

## What v0 does not measure yet

- More than 2 every-step episodes per cell, and decisions more often than every 20 steps.
- Larger models than Haiku.
- Changes the task text does not mention (hidden friction, drifting goals).
- A hybrid where the code calls the LLM when stuck (README question 6).

Papers are in [../../LITERATURE.md](../../LITERATURE.md). The behaviour-cloning experiment that used to live here is now the question 12 baseline in [../12-llm-vs-standard-training/baseline/](../12-llm-vs-standard-training/baseline/README.md).
