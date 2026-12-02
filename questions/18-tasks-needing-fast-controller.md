# Question 18

Group E. Limits of slow thinking. State: needs 16 and `llm_brain_small_controller`.

## Question
Which tasks always need a fast small controller under the LLM, however well it plans?

## Why it matters
This sets the remaining job of fast learned controllers. It also tells robot builders where to spend on fast hardware.

## Known work
none found

## Setup
- Envs: `balance_pole`, `catch_ball`, `moving_target`, `peg_slot` (new envs not yet registered).
- Arms: best LLM-only harness from 16 and 17 vs `llm_brain_small_controller`.
- Sweep: LLM delay 0.05, 0.5, 5, 20 s.

## What to measure
- Success rate per arm and delay.
- Gap between arms at each delay.
- LLM calls per success.

## What would answer it
- Some tasks fail without the small controller at every delay above a limit: list them.
- A planning LLM alone succeeds on all tasks at some delay: no task always needs the small controller.

## Needs
- Question 16 results.
- The `llm_brain_small_controller` harness.

## Public benchmark to scale up later
Kinetix: dynamic tasks to repeat at larger scale.

## Baseline
`scripted` (a fast controller with no LLM).
