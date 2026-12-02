# Question 18

Group E. Limits of slow thinking. State: ready: compare `llm_brain_small_controller` and `llm_every_step` at the same `--think-steps`.

## Question
Which tasks always need a fast small controller under the LLM, however well it plans?

## Why it matters
This sets the remaining job of fast learned controllers. It also tells robot builders where to spend on fast hardware.

## Known work
none found

## Setup
- Envs: `balance_pole`, `catch_ball`, `moving_target`, `peg_slot`.
- Arms: best LLM-only harness from 16 and 17 vs `llm_brain_small_controller`.
- Sweep: LLM delay 0.05, 0.5, 5, 20 s.

## What to measure
- Success rate per arm and delay.
- Gap between arms at each delay.
- LLM calls per success.

## What would answer it
- Some tasks fail without the small controller at every delay above a limit: list them.
- A planning LLM alone succeeds on all tasks at some delay: no task always needs the small controller.

## Start today
```bash
python -m harnesses.run --env balance_pole --harness llm_brain_small_controller \
    --backend claude_cli --model haiku --think-steps 20 --episodes 5
python -m harnesses.run --env balance_pole --harness llm_every_step --decide-every 5 \
    --backend claude_cli --model haiku --think-steps 20 --episodes 2
```

## Needs
- Question 16 results.

## Public benchmark to scale up later
Kinetix: dynamic tasks to repeat at larger scale.

## Baseline
`scripted` (a fast controller with no LLM).
