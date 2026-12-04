# the-new-robotics-research

English | [中文](README.zh.md)

**Fable 5.2 and GPT-6.2 beat trained robot models. What is robotics research now?**

Fable 5.2 (Anthropic) came out on 9 November 2026. GPT-6.2 Sol and GPT-6.2 Astra (OpenAI) came out on 17 November 2026.

LLMs that were never trained on robot data now beat trained robot models on public manipulation benchmarks. On the RoboDojo Sim leaderboard (2 Dec 2026), Fable 5.2 is listed as an unranked agent entry from Anthropic with a score of 64.90, against 43.80 for the top-ranked VLA (Era0). An LLM agent scored 85.6% on RoboLab-120 against 49.2% for the best VLA (AMP1, arXiv 2611.09892). This repo asks which parts of robotics research are replaced, which become tools an LLM calls, and which are still needed, and it tests each question at small scale on a CPU.

![The 7 environments, each played by its hand-written policy](assets/envs.png)

The 7 environments (red disc = the robot). Each one runs in under a second on a CPU and has a knob that makes it harder: number of blocks, target speed, slot clearance, thinking delay, view radius, memory delay. Animated versions: [push](assets/push.gif), [moving_target](assets/moving_target.gif), [peg_slot](assets/peg_slot.gif), [catch_ball](assets/catch_ball.gif), [balance_pole](assets/balance_pole.gif), [hidden_goal](assets/hidden_goal.gif), [shell_game](assets/shell_game.gif). Redraw them with `python assets/make_gifs.py`.

## Write the paper with us

We are writing one community paper on how an LLM should control a robot: Program, Train, Drive or Edit the weights. Pick an idea, run it with `python -m speedruns.rerun`, and post your score and GIF in a group. Contributors become co-authors or are acknowledged. First preprint: December 8, 2026. Start at [speedruns/README.md](speedruns/README.md).

| Group | Language | How to join |
|---|---|---|
| Discord | English | https://discord.gg/6AbXGpKTwN |
| WeChat 微信群 | 中文 | <img src="assets/groups/wechat.png" width="140" alt="WeChat group QR code"><br>Scan in WeChat. Valid until December 11, 2026. |
| Douyin 抖音群 | 中文 | <img src="assets/groups/douyin.png" width="140" alt="Douyin group code"><br>Scan in Douyin, or search group number 950479064119. Code valid until December 11, 2026. |
| RedNote 小红书群 | 中文 | <img src="assets/groups/rednote.png" width="140" alt="RedNote group QR code"><br>Scan in RedNote. Valid until January 1, 2027. |
| X | English | https://x.com/VukRosic99 |

Code expired? Message us on Discord or X for a new one.

## Before and after 17 November 2026

| Before: what robotics research worked on | After |
|---|---|
| VLA models | Fable 5.2 and GPT-6.2 Sol control the robot. |
| World action models | |
| Reinforcement learning | |
| Imitation learning | |
| Diffusion policies | |
| Sim-to-real transfer | |
| Motion planning | |
| Task planning | |
| Grasp prediction | |
| Robot foundation models | |

The right column is the claim this repo tests, not a settled fact. [AREAS.md](AREAS.md) gives a starting verdict for each old area (replaced, becomes a tool, still needed, unknown) and the test that would change it.

## Research questions

"Known" lists the closest published work, so nobody repeats a published result. "State" says whether v0 can run the question today or what it needs first. Under "State", "first numbers" means the v0 demo already gives a small-scale first look, not a result.

### A. Deciding every step vs writing code once

| # | Question | Known | State |
|---|---|---|---|
| 1 | On a task where nothing moves except the robot, does an LLM that writes the robot's code once succeed as often as an LLM that picks every move? | Astranomy (NVIDIA, Oct 2026): coding agent 74.8% vs raw arm commands 66.3% | track 1, 7-cell grid: code once never fell below every step in the 6 cells compared; both 100% on `push` with 1 block |
| 2 | When the target keeps moving, does code written once still work, or does the LLM need to keep deciding while the robot runs? | LIBERO-Dynamic (arXiv 2610.24579) tests moving objects with fixed trained models, not LLMs | track 1: target speed 0.5: code 20/20, every step 2/2; speed 0.85 (default) and 1.0: code 20/20, every step 0/2 |
| 3 | As the number of objects grows from 1 to 8, at what count does code written once stop working while step-by-step decisions still succeed? | none found | track 1, `push n_blocks` 1/2/4: code 100/100/35%, every step 100/0/0% (2 episodes) |
| 4 | If something unexpected happens halfway through (the block gets knocked away), can code written once recover, or only an LLM that keeps watching? | none found | track 1, `knock_at=100` on push: code 20/20, every step 0/2 |
| 5 | For the same number of successes, how many LLM calls and dollars does each way cost? | none found that compares cost per success | track 1: where both succeed (push 1 block, target speed 0.5), code once costs 35 to 140 times less per success |
| 6 | Should the LLM step in every step, every few steps, or only when the code reports it is stuck, and which gives the most successes per LLM call? | System Switch (arXiv 2610.09683) gates a slow model in a game, not a robot | ready: `llm_brain_small_controller` (no runs yet) |

### B. What form the LLM's answer takes

| # | Question | Known | State |
|---|---|---|---|
| 7 | Can an LLM write a fixed list of moves that finishes a task with no feedback from the world, and on which tasks does that break? | none found | needs a trajectory harness |
| 8 | Can an LLM write the weights of a small robot network directly as numbers, with no training, and up to what size (14, 100, 1,000 or 10,000 numbers) does that network still work? | none found for robot policies | needs a weights harness |
| 9 | On the same task, which form succeeds most often: code, a list of moves, or weights? | none found | needs 7 and 8 |

### C. Older robotics methods as tools

| # | Question | Known | State |
|---|---|---|---|
| 10 | If the LLM can call a VLA with commands like "pick up the red block", does it beat both the LLM alone and the VLA alone? | AMP1 (arXiv 2611.09892): LLM agent 85.6% vs best VLA 49.2%; GR00T 2 puts an LLM agent on top of a trained model. Neither compares LLM + VLA against both alone on one task | ready: `llm_calls_tools`; its `skill` tool is the hand-written controller standing in for a trained skill (no runs yet) |
| 11 | Of the older methods (VLA, grasp model, motion planner, RL skill), which one helps an LLM most as a tool, and on which tasks? | Dex-S0 (arXiv 2611.38281): 3% to 63% on precision tasks once an LLM steers a learned hand controller | ready: `llm_calls_tools` with `move_to`, `hold`, `skill`; other tools not built (no runs yet) |

### D. The LLM improving robot models

| # | Question | Known | State |
|---|---|---|---|
| 12 | Given the same demonstrations and 10 minutes of CPU, can an LLM train a robot policy that beats the standard training recipe? | Eureka (arXiv 2310.12931): an LLM writes reward code for RL. None found for an LLM against plain behaviour cloning | baseline ready: `tracks/12-llm-vs-standard-training/baseline/`; behaviour cloning matches Haiku code at 100 demos on `push` |
| 13 | Given a trained robot policy that fails 30% of the time, can an LLM find the cause and fix it? | none found | needs a failing policy and a fixing harness |
| 14 | Can an LLM shrink a robot policy to one 10 times smaller that succeeds just as often? | none found | needs a compression harness |
| 15 | With no human demonstrations, can an LLM write a simulator expert, make its own training data and train a working policy? | Demonstration-Free Robotic Control (arXiv 2601.20334): with zero demos, LLM agents come close to VLAs trained on 100 demos or fewer; From Robot-Use To Robot-Dev Agents (cleo.blog): an LLM builds a simulation, makes data and trains a small model for air hockey | needs a harness where the LLM writes the expert |

### E. Limits of slow thinking

| # | Question | Known | State |
|---|---|---|---|
| 16 | When the world keeps moving while the LLM thinks, what is the slowest thinking time (0.05, 0.5, 5 or 20 s per decision) at which catching a ball, balancing a pole and carrying an object still succeed? | Real-Time Chunking (arXiv 2506.07339) sweeps delay for one trained model; RoboDojo pauses physics while the model thinks | envs ready: `catch_ball`, `balance_pole` and `moving_target` take `delay_steps`; the scripted controller already fails past 6 steps on `balance_pole`. LLM harnesses take `--think-steps` or `--world-hz` (no runs yet); a carry-an-object env is missing |
| 17 | If the LLM is told how slow it is, can it plan ahead (aim where the ball will be) and recover the lost success? | none found for LLMs | ready: `--tell-delay` (no runs yet) |
| 18 | Which tasks always need a fast small controller under the LLM, however well it plans? | none found | ready: brain harness vs every step at the same `--think-steps` (no runs yet) |

Each question has its own file with a setup and a start command in [questions/](questions/README.md). Ideas that do not have a question file yet are in [IDEAS.md](IDEAS.md) as I1 to I16. New ones from comments go there, with credit.

## Quick start

```bash
pip install -r requirements.txt
bash demo.sh
```

The demo runs in under a second on a CPU and needs no API key. It uses the `replay` backend, which plays back recorded Claude Haiku transcripts. It compares three ways to control the robot (`scripted`, `llm_every_step`, `llm_writes_code`) on two environments (`push`, `moving_target`).

To run one setting yourself:

```bash
python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20
```

To use a live model, switch the backend to `claude_cli`, `codex_cli`, or `command` (any CLI that reads the prompt on stdin). You use your own agent and your own account. See [tutorials/01-first-harness.md](tutorials/01-first-harness.md).

## What you will see

```
harness          env            model             eps  success  calls/ep  tokens/ep   usd/ep  llm s/ep
scripted         push           none               20     100%      0.00          0  0.00000      0.00
llm_every_step   push           claude-haiku-5-5    2     100%      7.50      27790  0.00779     79.16
llm_writes_code  push           claude-haiku-5-5   20     100%      0.05        513  0.00022      1.99
scripted         moving_target  none               20     100%      0.00          0  0.00000      0.00
llm_every_step   moving_target  claude-haiku-5-5    2       0%     10.00      35053  0.00933     91.79
llm_writes_code  moving_target  claude-haiku-5-5   20     100%      0.05        227  0.00008      0.79
```

What this shows at small scale:
- On `push`, both LLM ways succeed. Writing code once costs about 35 times less per episode, because one LLM call serves all 20 episodes.
- On `moving_target`, the LLM deciding every 20 steps fails both episodes: the target moves away while each action is held. The code Haiku wrote once succeeds in all 20.
- `llm s/ep` is the LLM time recorded in the live runs (about 10 s per Haiku call). The replay itself takes under a second.
- `llm_every_step` has only 2 episodes per environment. That is a first look, not a result.

Every run adds one row per episode to `results/runs.jsonl` with these fields: `model`, `harness`, `env`, `seed`, `success`, `score`, `steps`, `wall_s`, `llm_calls`, `tokens_in`, `tokens_out`, `usd`, `backend`.

## Four ways an LLM can control a robot

| Harness | What the LLM does | LLM calls per episode | Example from the literature | In v0 |
|---|---|---|---|---|
| `llm_every_step` | Looks at the state and picks the next action, every `decide_every` steps | many | Astranomy, raw arm commands: 66.3% (NVIDIA, Oct 2026); 9 models sending direct arm commands to real arms (arXiv 2610.25287) | yes |
| `llm_writes_code` | Writes a Python policy once; the code then runs with no LLM in the loop | one (or a few, if it fixes its code) | Code as Policies (arXiv 2209.07753); Pixel Code Policy (arXiv 2611.40331); Astranomy, coding agent: 74.8% | yes |
| `llm_calls_tools` | Plans and calls tools; v0 has `move_to` (planner stand-in), `hold` and `skill` (a trained-skill stand-in) | a few per subtask | AMP1 (arXiv 2611.09892) writes its own skills; GR00T 2 puts an LLM agent on top of a trained model | yes, no replays |
| `llm_brain_small_controller` | The LLM writes a small controller that runs every step, and rewrites it on a timer or when stuck | one per plan update | Dex-S0 (arXiv 2611.38281): 3% to 63% on precision and tool tasks once the LLM steers a learned hand controller | yes, no replays |

Thinking clock: `--think-steps N` (or `--world-hz H`, which turns each call's measured latency into steps) lets the world move on while the LLM thinks; the robot keeps its old action until the answer lands. `--tell-delay` tells the LLM how late it is. Off by default, so the demo replays are unchanged.

Two baselines sit next to these: `scripted` (a hand-written controller, in v0) and `learned_policy` (a small network trained on demonstrations, planned as a harness; the question 12 baseline already trains one).

## Folder map

```
the-new-robotics-research/
  README.md          this file (Chinese: README.zh.md)
  AREAS.md           the 10 old research areas: verdict, evidence, test, track
  IDEAS.md           ideas I1-I16 that do not have a question file yet
  LITERATURE.md      papers grouped by area: what each shows, what it leaves open
  CONTRIBUTING.md    how to add a harness, environment, track, code policy or results
  CREDITS.md         who added what
  demo.sh            1-minute CPU demo, no API key
  requirements.txt
  envs/              small 2D environments: push, moving_target (with LLM replays), plus peg_slot,
                     catch_ball, balance_pole, hidden_goal, shell_game; see envs/README.md, envs/NEW-ENVS.md
  questions/         one file per research question below: setup, start command, what counts as an answer
  harnesses/         ways to control the robot, plus the runner; see harnesses/README.md
  results/           runs.jsonl, one row per episode
  tracks/            research tracks, one folder each
  tutorials/         step-by-step guides
  benchmarks/        get.sh (pinned clone) + run.py stub per public benchmark: RoboDojo, LIBERO, ManiSkill3,
                     RoboTwin 2.0, SimplerEnv, Meta-World, CALVIN, RoboCasa, Kinetix. Nothing is vendored
  baselines/         models.json (24 VLAs, small policies, LLM-controller repos) + get_model.py (--list, --dry-run)
```

## Open tracks

| # | Track | Question | State |
|---|---|---|---|
| 1 | [Code once vs every step](tracks/01-code-once-vs-every-step/QUESTION.md) | When does code written once stop working, so the LLM must decide every step? | v0: `bash tracks/01-code-once-vs-every-step/run.sh` |
| 2 | The world doesn't wait | At what world speed does LLM thinking time break the task? | planned |
| 3 | Which simulator error breaks a policy | Which single physics error hurts most: friction, mass, contact, delay, sensor noise or timestep? | planned |
| 4 | The last millimeter | As clearance tightens, which part fails first: perception, the action head, or action chunks? | planned |
| 5 | Memory vs delay | How does success fall as the delay between seeing a cue and using it grows? | planned |
| 12 | [LLM vs standard training](tracks/12-llm-vs-standard-training/baseline/README.md) | Can an LLM train a robot policy that beats the standard recipe? | baseline: `bash tracks/12-llm-vs-standard-training/baseline/run.sh` |

Details in [tracks/README.md](tracks/README.md).

## Contribute

You can add a harness, an environment, a track, a code policy written by your own agent, or result rows. Read [CONTRIBUTING.md](CONTRIBUTING.md). Contributors use their own agents and keys.

## Credits

Everyone who adds something is listed in [CREDITS.md](CREDITS.md).
