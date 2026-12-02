# Question 17

Group E. Limits of slow thinking. State: ready: add `--tell-delay` to a question 16 run; it adds one prompt line saying how late the answer lands.

## Question
If the LLM is told how slow it is, can it plan ahead (aim where the ball will be) and recover the lost success?

## Why it matters
Knowing the delay lets a controller predict forward instead of reacting to old data. If this works, slow models can control faster tasks than question 16 suggests.

## Known work
none found for LLMs

## Setup
- Envs: `catch_ball`, `balance_pole`, `moving_target`.
- Arms: the LLM told its delay (already in `describe()` and `obs_delay_steps`) vs not told.
- Harnesses: `llm_every_step` and `llm_writes_code` (code can extrapolate by itself).

## What to measure
- Success rate per delay, told vs not told.
- Fraction of the lost success recovered.
- LLM calls per success.

## What would answer it
- Told LLMs recover most of the loss: give every slow controller its delay.
- Telling does not help: the delay limit from question 16 is a hard limit.

## Start today
```bash
python -m harnesses.run --env moving_target --harness scripted --delay-steps 10 --episodes 20
```
(the `moving_target` scripted policy already extrapolates over the delay)

```bash
python -m harnesses.run --env catch_ball --harness llm_every_step --decide-every 5 \
    --backend claude_cli --model haiku --think-steps 10 --tell-delay --episodes 2
```

## Needs
- Question 16 results.
- A 'not told' prompt variant that hides `obs_delay_steps`.

## Public benchmark to scale up later
Kinetix: repeat with its dynamic tasks.

## Baseline
The `catch_ball` and `balance_pole` scripted policies, which do not extrapolate.
