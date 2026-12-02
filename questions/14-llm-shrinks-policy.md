# Question 14

Group D. The LLM improving robot models. State: needs a compression harness.

## Question
Can an LLM shrink a robot policy to one 10 times smaller that succeeds just as often?

## Why it matters
Small policies run faster, which matters for the speed limits in group E. Labs compress policies to fit them on robot hardware.

## Known work
none found

## Setup
- Envs: `push`, `moving_target`, `balance_pole` (new).
- Start: a behaviour cloning policy, then the LLM produces one with 10 times fewer parameters (any method: distill, prune, rewrite as code).
- Sweep: shrink factor 2, 10, 100.

## What to measure
- Success rate of the small policy vs the original.
- Parameter count.
- Run time per step.

## What would answer it
- The LLM reaches 10 times smaller at equal success: report how.
- Success drops at 10 times smaller: report the largest factor with no drop.

## Needs
- A compression harness.
- A trained starting policy per env.

## Public benchmark to scale up later
LIBERO: compress a trained policy on its suites.

## Baseline
Plain distillation into a 10 times smaller network with no LLM.
