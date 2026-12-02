# Question 16

Group E. Limits of slow thinking. State: ready: `--think-steps N` or `--world-hz H` on `llm_every_step`, `llm_brain_small_controller` and `llm_calls_tools`; `catch_ball` and `balance_pole` are registered. A carry-an-object env is missing.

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
(scripted reference)

```bash
# the world moves 10 steps while the LLM thinks
python -m harnesses.run --env catch_ball --harness llm_every_step --decide-every 5 \
    --backend claude_cli --model haiku --think-steps 10 --episodes 2
# or turn each call's real latency into steps: a 2 s answer in a 10 Hz world = 20 steps
python -m harnesses.run --env catch_ball --harness llm_every_step --decide-every 5 \
    --backend claude_cli --model haiku --world-hz 10 --episodes 2
```
Sweep `--think-steps` (or `--world-hz`) to find where success falls. Rows record `mean_delay_steps`.

## Needs
- A carry-an-object env.

## Public benchmark to scale up later
Kinetix: its 2D physics tasks are dynamic and run fast.

## Baseline
`scripted` at the same delays (does not compensate for delay).
