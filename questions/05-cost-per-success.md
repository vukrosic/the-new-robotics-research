# Question 5

Group A. Deciding every step vs writing code once. State: first numbers: code about 35 times cheaper per episode on `push`.

## Question
For the same number of successes, how many LLM calls and dollars does each way cost?

## Why it matters
Success alone hides that one way may cost 100 times more. Labs pick a method by success per dollar, not success alone.

## Known work
none found that compares cost per success

## Setup
- Envs: `push`, `moving_target`, then the new envs once registered.
- Harnesses: `llm_every_step`, `llm_writes_code`, `scripted`.
- Sweep: number of episodes served by one written program (1, 20, 100), model, `decide_every`.

## What to measure
- LLM calls per success.
- usd per success and tokens per success.
- LLM seconds per success.

## What would answer it
- One way costs less per success on every env: report the ratio per env.
- The cheaper way flips by env (for example every-step is cheaper per success where code fails): report where.

## Start today
```bash
python -m harnesses.run --env all --harness all --backend replay --episodes 20 --every-step-episodes 2
```

## Needs
- More every-step episodes for a stable cost estimate (live runs).

## Public benchmark to scale up later
RoboDojo: add cost per success next to its success column.

## Baseline
`scripted` (zero LLM cost) as the floor.
