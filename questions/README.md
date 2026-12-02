# Research questions

One file per question from the README. Each file gives the question, known work, setup, what to measure, what result answers it either way, the start command or what it needs, a public benchmark to scale up later, and a baseline.

Groups: A = deciding every step vs writing code once; B = what form the LLM's answer takes; C = older robotics methods as tools; D = the LLM improving robot models; E = limits of slow thinking.

| # | Question | Group | State | File |
|---|---|---|---|---|
| 1 | On a task where nothing moves except the robot, does an LLM that writes the robot's code once succeed as often as an LLM that picks every move? | A | first numbers: both 100% on `push` | [01-code-once-vs-every-step-static.md](01-code-once-vs-every-step-static.md) |
| 2 | When the target keeps moving, does code written once still work, or does the LLM need to keep deciding while the robot runs? | A | first numbers: code 20/20, every step 0/2 on `moving_target` | [02-code-once-moving-target.md](02-code-once-moving-target.md) |
| 3 | As the number of objects grows from 1 to 8, at what count does code written once stop working while step-by-step decisions still succeed? | A | first numbers: `push n_blocks` 1/2/4: code 100/100/35%, every step 100/0/0% | [03-object-count.md](03-object-count.md) |
| 4 | If something unexpected happens halfway through (the block gets knocked away), can code written once recover, or only an LLM that keeps watching? | A | first numbers: `knock_at=100` on `push`: code 20/20, every step 0/2 | [04-mid-episode-disturbance.md](04-mid-episode-disturbance.md) |
| 5 | For the same number of successes, how many LLM calls and dollars does each way cost? | A | first numbers: code about 35 times cheaper per episode on `push` | [05-cost-per-success.md](05-cost-per-success.md) |
| 6 | Should the LLM step in every step, every few steps, or only when the code reports it is stuck, and which gives the most successes per LLM call? | A | ready: `llm_brain_small_controller` | [06-when-llm-steps-in.md](06-when-llm-steps-in.md) |
| 7 | Can an LLM write a fixed list of moves that finishes a task with no feedback from the world, and on which tasks does that break? | B | needs a trajectory harness | [07-open-loop-move-list.md](07-open-loop-move-list.md) |
| 8 | Can an LLM write the weights of a small robot network directly as numbers, with no training, and up to what size (14, 100, 1,000 or 10,000 numbers) does that network still work? | B | needs a weights harness | [08-llm-writes-weights.md](08-llm-writes-weights.md) |
| 9 | On the same task, which form succeeds most often: code, a list of moves, or weights? | B | needs 7 and 8 | [09-code-vs-moves-vs-weights.md](09-code-vs-moves-vs-weights.md) |
| 10 | If the LLM can call a VLA with commands like "pick up the red block", does it beat both the LLM alone and the VLA alone? | C | ready: `llm_calls_tools` (skill tool = hand-written stand-in) | [10-llm-plus-vla.md](10-llm-plus-vla.md) |
| 11 | Of the older methods (VLA, grasp model, motion planner, RL skill), which one helps an LLM most as a tool, and on which tasks? | C | ready: `llm_calls_tools` with `move_to`, `hold`, `skill`; other tools not built | [11-which-old-method-as-tool.md](11-which-old-method-as-tool.md) |
| 12 | Given the same demonstrations and 10 minutes of CPU, can an LLM train a robot policy that beats the standard training recipe? | D | baseline ready: track 12 trains behaviour cloning | [12-llm-vs-standard-training.md](12-llm-vs-standard-training.md) |
| 13 | Given a trained robot policy that fails 30% of the time, can an LLM find the cause and fix it? | D | needs a failing policy and a fixing harness | [13-llm-debugs-failing-policy.md](13-llm-debugs-failing-policy.md) |
| 14 | Can an LLM shrink a robot policy to one 10 times smaller that succeeds just as often? | D | needs a compression harness | [14-llm-shrinks-policy.md](14-llm-shrinks-policy.md) |
| 15 | With no human demonstrations, can an LLM write a simulator expert, make its own training data and train a working policy? | D | needs a harness where the LLM writes the expert | [15-no-demos-llm-expert.md](15-no-demos-llm-expert.md) |
| 16 | When the world keeps moving while the LLM thinks, what is the slowest thinking time (0.05, 0.5, 5 or 20 s per decision) at which catching a ball, balancing a pole and carrying an object still succeed? | E | ready: `--think-steps` / `--world-hz`; carry-an-object env missing | [16-thinking-time-limit.md](16-thinking-time-limit.md) |
| 17 | If the LLM is told how slow it is, can it plan ahead (aim where the ball will be) and recover the lost success? | E | ready: `--tell-delay` | [17-plan-ahead-for-delay.md](17-plan-ahead-for-delay.md) |
| 18 | Which tasks always need a fast small controller under the LLM, however well it plans? | E | ready: brain harness vs every step at the same `--think-steps` | [18-tasks-needing-fast-controller.md](18-tasks-needing-fast-controller.md) |

The new environments these files mention (`peg_slot`, `catch_ball`, `balance_pole`, `hidden_goal`, `shell_game`) are described in [../envs/NEW-ENVS.md](../envs/NEW-ENVS.md).
