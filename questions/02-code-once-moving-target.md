# Question 2

Group A. Deciding every step vs writing code once. State: first numbers: code 20/20, every step 0/2 on `moving_target`.

## Question
When the target keeps moving, does code written once still work, or does the LLM need to keep deciding while the robot runs?

## Why it matters
Real tasks have objects and people that move during the task. If code written once handles motion, LLM latency stops mattering on these tasks.

## Known work
LIBERO-Dynamic (arXiv 2610.24579) tests moving objects with fixed trained models, not LLMs

## Setup
- Env: `moving_target`; later `catch_ball`.
- Harnesses: `llm_writes_code`, `llm_every_step`.
- Sweep: `--env-kw target_speed=` (default 0.85), `decide_every` in 1, 5, 20, `--delay-steps` in 0, 5, 10.

## What to measure
- Success rate and mean score.
- LLM calls per success.
- The target speed at which each harness drops below 50% success.

## What would answer it
- Code written once keeps high success at every target speed: continuous LLM decisions are not needed for this kind of motion.
- Code written once fails above some speed or path randomness while every-step succeeds: record that threshold.

## Start today
```bash
python -m harnesses.run --env moving_target --harness all --backend replay --episodes 20 --every-step-episodes 2
```

## Needs
- A target-speed option in `moving_target`.
- More every-step episodes (live runs).

## Public benchmark to scale up later
LIBERO (the LIBERO-Dynamic variant listed under Known adds moving objects).

## Baseline
`scripted` (feedforward plus proportional tracking, 100% on `moving_target`).
