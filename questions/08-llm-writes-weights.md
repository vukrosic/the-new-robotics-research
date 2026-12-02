# Question 8

Group B. What form the LLM's answer takes. State: needs a weights harness.

## Question
Can an LLM write the weights of a small robot network directly as numbers, with no training, and up to what size (14, 100, 1,000 or 10,000 numbers) does that network still work?

## Why it matters
If an LLM can write weights, it can produce learned-policy forms without data or training. The size limit shows how far direct weight writing scales.

## Known work
none found for robot policies

## Setup
- Envs: `balance_pole` (new; a linear policy with 4 weights works), `moving_target`, `push`.
- Harness: a weights harness: fixed architecture, the LLM returns the numbers.
- Sweep: network size 14, 100, 1,000, 10,000 numbers; one rewrite after a failed test episode or none.

## What to measure
- Success rate per size.
- Tokens per success.
- Largest size with success above 50%.

## What would answer it
- Written weights work up to some size: report that size per env.
- Written weights fail even at 14 numbers: direct weight writing is not a usable form at this scale.

## Needs
- A weights harness with a numpy forward pass.
- Fixed architectures per size.

## Public benchmark to scale up later
Meta-World: its low-dimensional state inputs suit small networks.

## Baseline
The same network trained by behaviour cloning on scripted demonstrations.
