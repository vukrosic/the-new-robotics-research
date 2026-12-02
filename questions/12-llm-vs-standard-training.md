# Question 12

Group D. The LLM improving robot models. State: baseline ready: track 1 trains behaviour cloning.

## Question
Given the same demonstrations and 10 minutes of CPU, can an LLM train a robot policy that beats the standard training recipe?

## Why it matters
If yes, the LLM replaces the ML engineer who tunes training, not only the controller. The comparison has a fixed budget, so the result is clear either way.

## Known work
Eureka (arXiv 2310.12931): an LLM writes reward code for RL. None found for an LLM against plain behaviour cloning

## Setup
- Envs: `push`, `moving_target`, then `peg_slot` and `catch_ball` (new).
- Data: scripted demonstrations at 10, 100, 1,000 episodes.
- Arms: standard behaviour cloning recipe; the LLM writes the training script (model, loss, data handling) under the same 10 CPU minutes.

## What to measure
- Success rate of the trained policy.
- CPU time used.
- LLM calls and usd for the training script.

## What would answer it
- The LLM-written recipe beats standard behaviour cloning at a fixed demo count: report the gain.
- Standard behaviour cloning matches or wins: the LLM adds nothing to training here.

## Start today
The behaviour-cloning baseline lives under `tracks/` (track 1 in the README; that folder is being reorganized, see `tracks/README.md` for the current command).

## Needs
- A harness where the LLM writes and runs a training script within a CPU time limit.

## Public benchmark to scale up later
LIBERO: its standard demonstration sets make the comparison direct.

## Baseline
Behaviour cloning from the track 1 baseline.
