# More ideas

The main list is the 18 numbered questions in [questions/](questions/README.md). This file holds ideas that do not have a question file yet. They use the ids I1, I2, ... so they never clash with question numbers.

To take an idea, open an issue with its id. When it is ready to work on, write it up as question 19, 20, ... in `questions/` and remove it here.

| Id | Idea | Theme | Harness + env |
|---|---|---|---|
| I1 | At what demo count does a small trained policy beat code an LLM writes from the same demos? | code vs weights | `llm_writes_code` vs the question 12 behaviour-cloning baseline on `push`, sweeping demo count |
| I2 | With 20% of demos replaced by failed or noisy ones, which breaks first, the code policy or the trained one? | bad demonstrations | as I1, with corrupted demos |
| I3 | Which task property moves the crossover in I1: number of objects, random friction, moving targets, image vs state, clutter? | code vs weights | as I1 on `push` (`n_blocks`) and `moving_target` (`target_speed`) |
| I4 | Does a small learned correction on top of the LLM's code beat both at every demo count? | hybrid policies | `llm_writes_code` + a residual trained policy on `push` |
| I5 | Does a harness built for one task family beat a general harness on that family, and lose elsewhere? | specialized harnesses | a specialized `llm_writes_code` prompt vs the general one on `push` and `moving_target` |
| I6 | Which single physics error hurts a policy most: friction, mass, contact stiffness, action delay, sensor noise or timestep? | sim gap | trained policy and `llm_writes_code` on `push` with one parameter shifted (track 3) |
| I7 | Is LLM-written code more or less sensitive to wrong physics than a trained policy? | sim gap | as I6 |
| I8 | With budget to measure one real physics number, which one should you measure? | sim gap | the I6 tolerance table |
| I9 | As clearance tightens, how much failure comes from perception, the action head, and action chunks? | last millimeter | trained policy heads on `peg_slot` (`clearance`, track 4) |
| I10 | Does LLM-written code lose the last millimeter at the same clearance as a trained policy? | last millimeter | `llm_writes_code` vs a trained policy on `peg_slot` |
| I11 | If the policy picks its own speed near contact, does it learn to slow down, and does that close most of the gap? | last millimeter | trained policy and `llm_writes_code` on `peg_slot` |
| I12 | How does success fall as the delay between seeing a cue and using it grows? | memory vs delay | trained policy memory designs on `shell_game` (`delay_steps`, track 5) |
| I13 | Does an LLM in the loop remember a cue better than a small policy when the world keeps moving while it thinks? | memory vs delay | `llm_every_step --think-steps` vs a trained policy on `shell_game` |
| I14 | Does an LLM that sees its own failed episodes write better code each round? | learning from interaction | `llm_writes_code` with several feedback rounds on `push`, `moving_target` |
| I15 | Can one published robot result be reproduced here at small scale in one command, and how big is the gap? | reproduction | any harness, on the env closest to the paper's task |
| I16 | Can an LLM write a new environment with task knobs that holds up under review? | LLM-made benchmarks | new env, checked with `scripted` and `llm_writes_code` |

Ideas from the earlier version of this file that are now numbered questions: zero demos (question 15), every step vs code once (1, 2, 6), a trained skill as a tool (10), a small tool for fewer LLM calls (5, 11), the LLM building its own training data (15), world speed vs thinking time (16), when to call the planner (6), plans that expect to be late (17).
