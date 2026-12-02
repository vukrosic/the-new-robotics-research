# Question 9

Group B. What form the LLM's answer takes. State: needs 7 and 8.

## Question
On the same task, which form succeeds most often: code, a list of moves, or weights?

## Why it matters
Each form suits different tasks, and a harness has to pick one. A ranking per task tells harness builders which form to ask for.

## Known work
none found

## Setup
- Envs: all registered envs plus the five new ones.
- Harnesses: `llm_writes_code`, the trajectory harness (7), the weights harness (8).
- Same model, same number of LLM calls per form.

## What to measure
- Success rate per form and env.
- usd per success.
- Rank of each form per env.

## What would answer it
- One form wins on every env: make it the default output.
- The winner depends on the env: report which env property picks which form.

## Needs
- The trajectory harness from question 7.
- The weights harness from question 8.

## Public benchmark to scale up later
Meta-World: rerun the three forms on its tasks.

## Baseline
`scripted` for each env.
