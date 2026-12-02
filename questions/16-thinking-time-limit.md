# Question 16

Group E. Limits of slow thinking. State: needs a thinking-clock option and new envs (`moving_target` already has `delay_steps`).

## Question
When the world keeps moving while the LLM thinks, what is the slowest thinking time (0.05, 0.5, 5 or 20 s per decision) at which catching a ball, balancing a pole and carrying an object still succeed?

## Why it matters
LLMs take seconds per decision while some tasks need answers in tenths of a second. The limit per task tells which tasks an LLM can control directly.

## Known work
Real-Time Chunking (arXiv 2506.07339) sweeps delay for one trained model; RoboDojo pauses physics while the model thinks

## Setup
- Envs: `catch_ball`, `balance_pole` (new, both have `delay_steps`), `moving_target` (`delay_steps`).
- Map thinking time to steps: `balance_pole` uses 0.02 s per step; set a seconds-per-step rate for the others.
- Harnesses: `llm_every_step` with a thinking clock; `scripted` with the same delays as a reference.

## What to measure
- Success rate per delay.
- The longest delay with success above 50%.
- Scripted reference: `balance_pole` 100% up to 6 steps (0.12 s), 5% at 7; `catch_ball` 100% at 0, 71% at 10, 42% at 20 steps.

## What would answer it
- Each task has a clear delay limit: report it in seconds per task.
- Success does not depend on delay for some task: that task does not need fast control.

## Start today
```bash
python -m harnesses.run --env moving_target --harness scripted --delay-steps 10 --episodes 20
```
(scripted reference only)

## Needs
- A thinking-clock option that turns real LLM time into world steps.
- Registering `catch_ball` and `balance_pole` (lines in `envs/NEW-ENVS.md`).
- A carry-an-object env.

## Public benchmark to scale up later
Kinetix: its 2D physics tasks are dynamic and run fast.

## Baseline
`scripted` at the same delays (does not compensate for delay).
