# Paper pick, 2026-12-04: should the LLM write the robot's code or pick its moves?

## Pick

**B, "Surprise map".** Code written once fails only on surprises it was not told about. An LLM that steps in when the code is stuck, and sees what it commanded next to how the robot actually moved, should recover most of every-step control's success at a fraction of the calls.

## What is known (gate 0)

| Paper | What it shows | What it leaves open |
|---|---|---|
| Code as Policies (2209.07753) | LLM-written code controls robots | static tasks, no surprises |
| Astranomy (NVIDIA, Oct 2026) | a coding agent beats raw arm commands, 74.8% vs 66.3% | no moving targets, no faults |
| VLCP (2608.16978) | rewriting the code every K steps beats writing it once per episode, 35.1% vs 3.5% (57 MuJoCo tasks); 27.3% of failed grasps recovered; about 10 queries per episode | timer trigger only, static tasks |
| URAI (2609.39018) | with the same tools, deciding after each tool call beats a program written in advance, 56% vs 24% | 5 tasks, no cost per success, no dynamics |
| CaP-X (2603.22435) | success depends on the abstraction level; multi-turn feedback helps | — |
| Act-Observe-Rewrite (2603.04466) | rewriting the code between trials | rewrites between trials, not within an episode |
| ALRM (2601.19510) | code is faster but brittle; tool mode 33 s → 83 s latency | static tasks |
| Direct control: 2609.24170, 2610.28259, AgentRoboCritic 2611.26613, 2610.25287 | LLM picking each move reaches 22–27% on RoboDojo; weak at precision and dynamics; latency blocks deployment | — |
| Harnesses: ManipISA 2612.05002, HexaShell 2610.23479, RoboScript/WICL 2611.12885, Body-Grounded Replanning 2609.30024 | 32.65%, 69.9%, 83.4%; event-triggered replanning on body-state events | — |
| Latency: VLALagBench 2611.03103, LIBERO-Dynamic 2610.24579, Reflex First 2506.07223 | 100 ms of lag nearly halves success on moving targets (for VLAs) | not LLM code vs LLM every step |

**Open gap:** no paper sweeps world dynamics (target speed; surprise type and rate; whether the LLM was told about the surprise) against all three arms (code once, every step, mix) with cost per success. No paper compares triggers for the mix (timer, after each tool call, stuck, raised by the code itself).

## Three options

**A. Speed map.**
- **Claim:** every-step success collapses once the target moves farther than the tolerance during one LLM think; code once stays flat.
- **Env:** moving_target, catch_ball, balance_pole with the thinking clock (`--think-steps`).
- **Arms:** code once, every step, mix.
- **Metric:** success against latency × speed / tolerance; calls and $ per success.
- **Why it transfers:** the axis has no units, so real latencies plug straight in (Astra 18.56 s per step vs π0.5 47 ms).
- **Risk:** the result is predictable from physics alone.

**B. Surprise map (pick).**
- **Claim:** see Pick.
- **Surprise classes:**
  - state jump (knock): code handles it;
  - dynamics fault (reversed axis, gain change, friction): code fails;
  - task change (a new instruction mid-episode): only an LLM handles it.
- **Second axis:** each class is run told and untold.
- **Env:** push, moving_target, hidden_goal.
- **Arms:** code once, every step, mix.
- **Metric:**
  - success;
  - LLM calls and $ per success;
  - steps from the surprise to recovery.
- **Why it transfers:** the classes map to real slips, worn or mis-wired joints, and people changing instructions. "Told vs untold" is what a system prompt can and cannot cover.

**C. When to step in.**
- **Claim:** a trigger the code raises itself, or one fired when the code is stuck, beats a fixed timer (VLCP) and deciding after every call (URAI) on successes per LLM call.
- **Env:** the same as B.
- **Arms:** the mix with 4 triggers.
- **Metric:** successes per LLM call; $ per success.
- **Why it transfers:** the trigger is the cost knob for any LLM-in-the-loop robot.
- **Risk:** this can be one section of B instead of its own paper.

**Plan:** B as the paper, with A's thinking clock as a second knob and C as its trigger section.

## Pilot (Haiku through the claude CLI, laptop, seconds per episode)

Env: moving_target, target speed 0.5. From step 100 the robot's x command is reversed. "Proprio" adds the commanded and measured velocities to the observation. "Told" adds one line saying an axis may reverse at an unknown step.

| Setting | Arm | Success | Score | LLM calls | $ total |
|---|---|---|---|---|---|
| no fault | scripted | 20/20 | — | 0 | 0 |
| no fault (replay) | code once | 20/20 | 1.00 | — | 0.0014 |
| no fault (replay) | every step | 2/2 | 0.69 | 10/ep | 0.019 |
| fault, untold | scripted | 0/20 | 0.36 | 0 | 0 |
| fault, untold | code once | 0/20 | 0.36 | 2 | 0.0037 |
| fault, untold | mix | 0/3 | 0.35 | 4/ep | 0.0265 |
| fault, untold | every step | 0/2 | 0.27 | 10/ep | 0.0177 |
| fault, untold + proprio | code once | 0/20 | 0.36 | 2 | 0.0040 |
| fault, untold + proprio | mix | 0/3 | 0.38 | 4/ep | 0.0342 |
| **fault, told + proprio** | **code once** | **20/20** | **0.99** | **1** | **0.0023** |
| no fault, told + proprio | code once | 20/20 | 1.00 | 1 | 0.0014 |

Earlier results from track 1, v0:
- A position knock does not separate the arms: code once scored 20/20 on push with knock_at=100.
- Every step went 0/2 on the same cell.

**Readout:**
1. **Told vs untold is the strongest axis found:** 0/20 vs 20/20 for code once, from one added sentence.
2. **Every arm fails on the untold fault:** the mix and every step do no better than code once.
3. **Two harness defects keep the mix from helping:**
   - Its stuck rule fires at step 40 with score 0.00, because the score window opens only at step 51. The first rewrite is wasted on every episode.
   - The rewrite prompt shows observations but not the commands sent, so the LLM cannot see that an axis reversed. Haiku's code also ignored the proprio fields: 0 uses of `robot_vx` or `cmd_vx` when untold.
4. **Not run:** every step with proprio, told or untold. The run was stopped.

## Next steps for B

1. **Fix the mix trigger.** Only call it stuck after the score window opens, or let the code raise a flag itself.
2. **Fix the rewrite prompt.** Put the last N (command, measured motion) pairs in it.
3. **Rerun the untold fault cell** with the mix and every step. Win condition: the mix succeeds on ≥ 50% of episodes at fewer than half of every step's calls.
4. **Add surprise classes:**
   - a gain change;
   - friction;
   - a mid-episode instruction change on hidden_goal.
5. **Add the thinking clock** as a second axis.
