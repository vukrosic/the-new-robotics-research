# Question 3

Group A. Deciding every step vs writing code once. State: `push` takes `n_blocks`; track 1 has first numbers (code 100/100/35%, every step 100/0/0% at 1/2/4 blocks).

## Question
As the number of objects grows from 1 to 8, at what count does code written once stop working while step-by-step decisions still succeed?

## Why it matters
Code must plan for every object in advance; every-step decisions can react to the scene as it changes. The crossover count says when a single program stops being enough.

## Known work
none found

## Setup
- Env: `push` with 1, 2, 4, 8 blocks, each with its own goal.
- Harnesses: `llm_writes_code`, `llm_every_step`.
- Sweep: object count 1, 2, 4, 8; 20 episodes per count.

## What to measure
- Success rate (all blocks in their goals) per count.
- Blocks placed per episode.
- LLM calls and usd per success.

## What would answer it
- Code written once keeps up with every-step decisions up to 8 objects: object count alone does not force step-by-step control.
- Code success falls below every-step success at some count: that count is the answer.

## Needs
- An `n_blocks` option in `push` with collisions between blocks.
- A multi-block scripted policy as a reference.
- Prompts that list all blocks.

## Public benchmark to scale up later
ManiSkill3: repeat on its multi-object tasks.

## Baseline
`scripted` multi-block policy (to be written with the option).
