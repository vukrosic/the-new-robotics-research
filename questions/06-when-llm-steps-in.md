# Question 6

Group A. Deciding every step vs writing code once. State: ready to run with `llm_brain_small_controller` and a live backend.

## Question
Should the LLM step in every step, every few steps, or only when the code reports it is stuck, and which gives the most successes per LLM call?

## Why it matters
Calling the LLM costs time and money; never calling it loses the ability to fix failures. The best schedule sets how a slow model and fast code share control.

## Known work
System Switch (arXiv 2610.09683) gates a slow model in a game, not a robot

## Setup
- Envs: `push`, `moving_target`, `hidden_goal` (new), later disturbance versions from question 4.
- Harness: `llm_brain_small_controller` with three schedules: fixed interval, code-reported stuck, both.
- Sweep: interval 1, 5, 20, 50; stuck rule (no progress for k steps, k in 10, 30).

## What to measure
- Success rate.
- Successes per LLM call.
- usd per success.

## What would answer it
- One schedule gives the most successes per call on every env: that becomes the default.
- The best schedule changes by env: report which env property (motion, search, disturbance) picks it.

## Start today
```bash
# only when stuck (score has not risen for 40 steps)
python -m harnesses.run --env moving_target --env-kw knock_at=100 --harness llm_brain_small_controller \
    --backend claude_cli --model haiku --stuck-window 40 --episodes 5
# on a timer, every 50 steps
python -m harnesses.run --env moving_target --env-kw knock_at=100 --harness llm_brain_small_controller \
    --backend claude_cli --model haiku --replan-every 50 --stuck-window 0 --episodes 5
```
The stuck signal is the env score not rising; `call_reasons` in each row says why each call happened.

## Needs
- Live runs with your own model; there are no replays for this harness yet.
- A stuck signal the controller code reports itself (v0 uses the env score).

## Public benchmark to scale up later
CALVIN: its long task chains test when to call the planner again.

## Baseline
`llm_every_step` with `decide_every` 1 and `llm_writes_code` (the two ends of the schedule).
