# Question 4

Group A. Deciding every step vs writing code once. State: `push` and `moving_target` take `knock_at`; track 1: code 20/20, every step 0/2 with `knock_at=100` on push.

## Question
If something unexpected happens halfway through (the block gets knocked away), can code written once recover, or only an LLM that keeps watching?

## Why it matters
Real robots get bumped, and objects slip. Code that reads the state every step may recover by itself; this tests whether it does.

## Known work
none found

## Setup
- Envs: `push` and `moving_target` with a disturbance at a set step (block or target moved to a random spot).
- Harnesses: `llm_writes_code`, `llm_every_step`.
- Sweep: disturbance step (25%, 50%, 75% of the episode), disturbance size (0.1, 0.3, 0.5 of the table).

## What to measure
- Success rate with and without the disturbance.
- Steps needed to recover.
- LLM calls per success.

## What would answer it
- Code written once recovers as often as every-step: watching with an LLM adds nothing for disturbances like these.
- Code written once fails after the disturbance while every-step recovers: list which disturbances break the code.

## Needs
- A `disturb_at` and `disturb_size` option in `push` and `moving_target`.
- Disturbance seeds drawn from the episode seed.

## Public benchmark to scale up later
RoboTwin 2.0: repeat with objects moved during the task.

## Baseline
`scripted` (reads the state every step, so it should recover).
