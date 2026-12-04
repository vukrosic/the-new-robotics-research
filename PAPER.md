# Program, Train, or Drive: Choosing How an LLM Controls a Robot

## Abstract

A frontier LLM can control a robot in three ways:
- **program** it, by writing fixed control code;
- **train** it, by producing a small learned policy;
- **drive** it, by choosing actions while the robot runs.

Recent papers test one way at a time, mostly on static tasks.

We compare all three on the same 2D simulated tasks, which run on a laptop CPU in seconds. Each task varies the situation:
- how fast the target moves;
- how many objects must be pushed;
- whether the robot is knocked mid-episode;
- whether a motor fails without warning.

**Program vs drive.** With Claude Haiku, code written once solved 20/20 episodes in 6 of 7 situations, at $0.00006–$0.0019 per success. Picking actions every 20 steps cost $0.008–$0.010 per success, 35–140× more. Driving was also slower: 160–250 s of LLM time for 2 episodes. It failed whenever the world changed during the LLM's thinking time:
- 0% when the target's speed doubled;
- 0% with 2 or more objects;
- 0% after a knock.

**Train.** A trained policy matched the written code only with enough data. A 4,994-parameter network, trained by behaviour cloning on demonstrations, reached:
- 2% success from 1 demonstration;
- 46% from 10;
- 90% from 30;
- 100% from 100.

The written code needed zero demonstrations and one LLM call.

**Where code breaks.** Code failed only on surprises nobody had described. An unannounced reversed motor axis dropped it from 20/20 to 0/20, and driving did no better (0/2). Adding one sentence that warned of possible faults, plus the robot's measured velocity in the observation, restored 20/20 at one call and $0.0023.

**Conclusion.** The best way depends on three questions:
- Does the world change faster than the LLM can respond?
- Can the possible surprises be written down in advance?
- How many demonstrations are available?

## Where each number comes from

| Claim | Source in this repo | Episodes |
|---|---|---|
| Program vs drive, 7 situations | `tracks/01-code-once-vs-every-step/results/sweep.jsonl` | code 20 per situation; drive 2 per situation |
| Behaviour cloning, 1–100 demos | `tracks/12-llm-vs-standard-training/baseline/results/sweep.jsonl` | 50 per demo count |
| Reversed axis, untold and told | pilot of 2026-12-04, see `questions/PAPER-PICK-2026-12-04.md` | 20 (code), 2–3 (drive, mix) |

## Before the abstract is final

1. **Drive with 10+ episodes per situation.** At 2 episodes now, every drive number is a weak estimate.
2. **The train arm, done by the LLM.** Here the LLM writes the reward and the training setup, and the policy trains on the CPU. The current train result is a behaviour-cloning network trained on scripted demonstrations, with no LLM involved.
3. **Train under surprises.** Run the trained policy on the knock, fast-target and reversed-axis situations.
4. **Program-then-step-in (the mix).** Before rerunning the reversed axis, fix two things:
   - the stuck trigger fires before scoring starts;
   - the rewrite prompt lacks the commands sent.
5. **Told without velocity.** Find which of the two changes restored the reversed-axis case.
