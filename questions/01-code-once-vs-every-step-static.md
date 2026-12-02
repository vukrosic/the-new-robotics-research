# Question 1

Group A. Deciding every step vs writing code once. State: first numbers: both 100% on `push`.

## Question
On a task where nothing moves except the robot, does an LLM that writes the robot's code once succeed as often as an LLM that picks every move?

## Why it matters
Writing code once needs one LLM call; picking every move needs dozens. If both succeed equally on static tasks, the cheaper way should be the default there.

## Known work
Astranomy (NVIDIA, Oct 2026): coding agent 74.8% vs raw arm commands 66.3%

## Setup
- Env: `push` (only the robot and the block it pushes move); later `peg_slot` (new, not yet registered).
- Harnesses: `llm_writes_code` and `llm_every_step`.
- Sweep: `decide_every` in 1, 5, 20; model (Haiku, a mid model, a top model); 20 or more episodes each.

## What to measure
- Success rate per harness.
- LLM calls per success and usd per success.
- Wall time per episode, including LLM time.

## What would answer it
- Code written once matches every-step success within a few points on every static env: code is the default for static tasks.
- Every-step clearly wins on some static env (for example `peg_slot` at small clearance): list which property of that env causes it.

## Start today
```bash
python -m harnesses.run --env push --harness all --backend replay --episodes 20 --every-step-episodes 2
```

## Needs
- More every-step episodes than 2 (live runs with your own CLI and account).

## Public benchmark to scale up later
LIBERO: rerun both harnesses on its static manipulation suites.

## Baseline
`scripted` (hand-written controller, already 100% on `push`).
