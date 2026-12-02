# Question 13

Group D. The LLM improving robot models. State: needs a failing policy and a fixing harness.

## Question
Given a trained robot policy that fails 30% of the time, can an LLM find the cause and fix it?

## Why it matters
Debugging trained policies takes a large share of robotics engineering time. A known, planted cause makes the result checkable.

## Known work
none found

## Setup
- Envs: `push`, `peg_slot` (new).
- Failing policies with planted causes: missing state input, wrong action scale, too few demos near the goal, observation delay.
- Harness: the LLM sees the code, data and failure rollouts, and may change any of them.

## What to measure
- Fraction of planted causes found.
- Success rate after the fix.
- LLM calls and usd per fixed policy.

## What would answer it
- The LLM finds most planted causes and restores success: debugging can be handed to it.
- The LLM misses most causes or fixes symptoms only: report which causes it misses.

## Needs
- A set of failing policies with planted causes.
- A fixing harness that lets the LLM edit and retrain.

## Public benchmark to scale up later
SimplerEnv: start from trained policies that fail on some of its tasks.

## Baseline
Retraining with more demos (the default fix without diagnosis).
