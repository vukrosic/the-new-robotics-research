# Question 15

Group D. The LLM improving robot models. State: needs a harness where the LLM writes the expert.

## Question
With no human demonstrations, can an LLM write a simulator expert, make its own training data and train a working policy?

## Why it matters
Human demonstrations are the most expensive part of imitation learning. If the LLM can write the expert, data collection becomes free.

## Known work
Demonstration-Free Robotic Control (arXiv 2601.20334): with zero demos, LLM agents come close to VLAs trained on 100 demos or fewer; From Robot-Use To Robot-Dev Agents (cleo.blog): an LLM builds a simulation, makes data and trains a small model for air hockey

## Setup
- Envs: `push`, `moving_target`, then `catch_ball` and `hidden_goal` (new).
- Pipeline: the LLM writes an expert, runs it to make demos, trains a small policy.
- Sweep: number of generated demos 10, 100, 1,000.

## What to measure
- Success of the trained policy.
- Success of the LLM expert itself.
- LLM calls and usd for the whole pipeline.

## What would answer it
- The policy trained on LLM-made data matches one trained on `scripted` demos: no demos needed.
- It falls short: report the gap per env and whether the expert or the training causes it.

## Needs
- A harness where the LLM writes the expert and the data loop.
- The behaviour cloning trainer from track 1 as a library.

## Public benchmark to scale up later
ManiSkill3: repeat with experts written for its tasks.

## Baseline
Behaviour cloning on `scripted` demonstrations of the same count.
