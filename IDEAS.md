# Open questions

These questions come from community discussions and from the author's notes. Each one names the harness and environment it would use. "new env" means the environment does not exist yet; adding it is part of the work.

All entries are open. To take one, open an issue with its number so others can see it is in progress. When it has a result, link the result here and change the state.

## Imitation learning: code vs weights

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 1 | At what demo count does a small trained policy beat code an LLM writes from the same demos? | code vs weights | `llm_writes_code` vs `learned_policy` on `push` (track 1) | community discussions | open |
| 2 | With 20% of demos replaced by failed or noisy ones, which breaks first, the code policy or the trained one? | bad demonstrations | `llm_writes_code` vs `learned_policy` on `push` | community discussions | open |
| 3 | Which task property moves the crossover: number of objects, random friction, moving targets, image vs state, clutter? | code vs weights | track 1 on `push`, `moving_target`, new envs with knobs | community discussions | open |
| 4 | Does a small learned correction on top of the LLM's code beat both at every demo count? | hybrid policies | `llm_writes_code` + residual `learned_policy` on `push` | community discussions | open |
| 5 | With zero demos, how close does LLM-written code get to a policy trained on 100 demos? | code vs weights | `llm_writes_code` vs `learned_policy` on `push` | author's notes | open |

## VLA models and robot foundation models: from policy to tool

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 6 | LLM in the loop every step, or LLM writes code once: which wins, and does mixing the two beat both? | agent in the loop vs offline code | `llm_every_step` vs `llm_writes_code` on `push`, `moving_target` | community discussions | open |
| 7 | Does a small trained skill given to the LLM as a tool raise success on precision tasks? | VLA as a tool | `llm_calls_tools` on a new precision env | community discussions | open |
| 8 | When the task is simple, does a small tool match the big LLM with far fewer LLM calls and tokens per success? | big brain, small tools | `llm_calls_tools` vs `llm_every_step` on `push`, scored by `llm_calls` and `tokens_in` per success | author's notes | open |
| 9 | Does a harness built for one task family beat a general harness on that family, and lose elsewhere? | specialized harnesses | a specialized variant of `llm_writes_code` vs the general one on `push` and `moving_target` | author's notes | open |
| 10 | The LLM builds a simulator, makes data and trains a small model, then steps out. Does that beat the LLM driving the robot itself? | robot-dev agents | `learned_policy` trained on LLM-made data vs `llm_every_step` on `moving_target` | author's notes | open |

## World action models and reinforcement learning: latency

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 11 | GPT-6 Astra takes 18.56 s per step, π0.5 takes 47 ms, and RoboDojo pauses physics while the model thinks. At what world speed does thinking time break success once the world keeps moving? | latency debate | `llm_every_step` on `moving_target` with the clock running (track 2) | community discussions | open |
| 12 | Below what world speed does latency cost nothing, as for a robot carrying dishes slowly? | latency debate | `llm_every_step` on `moving_target` at several speeds | author's notes | open |
| 13 | In a slow-planner, fast-controller robot, which planner call interval is best, and does a learned "call now" switch beat every fixed interval? | big brain, small controller | `llm_brain_small_controller` on `moving_target`, sweep `decide_every` | community discussions | open |
| 14 | If the LLM is told its own delay and plans for where things will be, does it lose nothing when it is 10 times slower? | plans that expect to be late | `llm_every_step` and `llm_writes_code` on `moving_target` | community discussions | open |

## Sim-to-real transfer

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 15 | Which single physics error hurts a policy most: friction, mass, contact stiffness, action delay, sensor noise or timestep? | sim gap | `learned_policy` and `llm_writes_code` on `push` with one parameter shifted (track 3) | community discussions | open |
| 16 | Is LLM-written code more or less sensitive to wrong physics than a trained policy? | sim gap | `llm_writes_code` vs `learned_policy` on `push` with shifted physics | author's notes | open |
| 17 | With budget to measure one real physics number, which one should you measure? | sim gap | track 3 tolerance table on `push` | community discussions | open |

## Diffusion policies, grasp prediction and motion planning: precision

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 18 | As clearance tightens, how much failure comes from perception, the action head, and action chunks? | last millimeter | `learned_policy` heads on a new peg-in-slot env (track 4) | community discussions | open |
| 19 | Does LLM-written code lose the last millimeter at the same clearance as a trained policy? | last millimeter | `llm_writes_code` vs `learned_policy` on a new peg-in-slot env | community discussions | open |
| 20 | If the policy picks its own speed near contact, does it learn to slow down, and does that close most of the gap? | last millimeter | `learned_policy` and `llm_writes_code` on a new peg-in-slot env | community discussions | open |

## Across areas: memory, learning, reproduction

| # | Question | Theme | Harness + env | Source | State |
|---|---|---|---|---|---|
| 21 | How does success fall as the delay between seeing a cue and using it grows? | memory vs delay | `learned_policy` memory designs on a new shell-game env (track 5) | community discussions | open |
| 22 | Does an LLM in the loop remember a cue better than a small policy when the world keeps moving while it thinks? | memory vs delay | `llm_every_step` vs `learned_policy` on a new shell-game env | author's notes | open |
| 23 | Does an LLM that sees its own failed episodes write better code each round, so it learns through interaction and not only from what it already knows? | knowledge vs learning | `llm_writes_code` with feedback rounds on `push`, `moving_target` | community discussions | open |
| 24 | Many published robot results do not reproduce. Can one claimed result be reproduced here at small scale in one command, and how big is the gap? | reproduction pain | any harness, on the env closest to the paper's task | community discussions | open |
| 25 | Building a benchmark by hand takes about half a year. Can an LLM write a new environment with task knobs that holds up under review? | reproduction pain | new env, checked with `scripted` and `llm_writes_code` | community discussions | open |
