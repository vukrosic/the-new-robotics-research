# Plan: Program, Train, or Drive

**Goal:** find the rule for when an LLM should program a robot, train a policy for it, or drive it live, and how to combine the three.

**Working rule to test:** simple task → the LLM writes the code. Complex task → the LLM builds a simulation and trains a policy in it. Fast-changing world → never drive live.

**Deadline:** preprint on arXiv by **Tue 2026-12-08**.

| Date | Milestone |
|---|---|
| Fri 12-04 | Tasks posted, people claim them |
| Sun 12-06 23:59 | All results in as pull requests |
| Mon 12-07 | Figures and text written |
| Tue 12-08 | Preprint submitted |

## Tasks (independent: no task needs another's output)

| # | Task | Files | Done means | Owner |
|---|---|---|---|---|
| T1 | Drive: rerun every track 1 setting with 10 episodes | `tracks/01-*` | new rows in `sweep.jsonl` | |
| T2 | Train: the LLM writes the reward and training loop, and a policy trains on the CPU | new `harnesses/llm_trains.py` | success and LLM calls on push and moving_target | |
| T3 | Train under surprises: run the behaviour-cloning policy on the knock, fast-target and reversed-axis settings | `tracks/12-*` | 1 table | |
| T4 | Mix: fix the stuck trigger, put command history in the rewrite prompt, rerun the reversed axis | `harnesses/llm_brain_small_controller.py` | mix result vs program and drive | |
| T5 | Stronger models: rerun program and drive with Sonnet or Opus | results only | 1 column per model | |
| T6 | Complex task: one env where the written code fails and training wins (more blocks, obstacles) | new `envs/*.py` | 3 arms on it | |
| T7 | Related work: 1 table of the closest papers | `paper/` | 15–25 rows | |
| T8 | Figures: rebuild Figure 1 from all results with readable fonts | `paper/figures/` | 1 script that regenerates every figure | |

**After the preprint (v2):** writing weights directly, 3D benchmarks, video input.

## Rules

- Claim a task in the group, then open a pull request with its results.
- Every result comes with the command that reproduces it.
- **Credit:** a result in the paper or a written section makes you an author; a merged pull request makes you a named contributor.
