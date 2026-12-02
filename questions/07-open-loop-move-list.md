# Question 7

Group B. What form the LLM's answer takes. State: needs a trajectory harness.

## Question
Can an LLM write a fixed list of moves that finishes a task with no feedback from the world, and on which tasks does that break?

## Why it matters
A move list is the simplest output form and needs no runtime code. Where it breaks shows which tasks truly need feedback.

## Known work
none found

## Setup
- Envs: `push`, `moving_target`, `peg_slot` (new; actuator noise makes open loop drift), `hidden_goal` (new).
- Harness: a trajectory harness: the LLM sees the first observation and returns a list of (vx, vy), one per step.
- Sweep: env, noise level in `peg_slot`, model.

## What to measure
- Success rate.
- Final distance to goal.
- Tokens per success (long lists are expensive).

## What would answer it
- Move lists succeed on static, low-noise tasks: list them.
- Move lists fail even on `push`: feedback is needed for nearly all tasks here.

## Needs
- A trajectory harness.
- A parser for long action lists.

## Public benchmark to scale up later
Meta-World: run move lists on its state-based tasks.

## Baseline
`llm_writes_code` (same single call, but closed loop).
