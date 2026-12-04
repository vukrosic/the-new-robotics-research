# Speedruns

**Purpose:** track the research. Each speedrun gives only a task. Anyone may use any method and any LLM. Every run records which method and which LLM it used, so the record table shows which method wins on which task.

## Setup

Tested on Python 3.12, laptop CPU, no GPU needed.

```bash
git clone https://github.com/vukrosic/the-new-robotics-research.git
cd the-new-robotics-research
pip install -r requirements.txt
```

Score a policy that is already in the repo (the 7% Kitchen record, 5 seeds):

```bash
python -m speedruns.eval --task kitchen --policy speedruns/runs/kitchen/opus-program/2026-12-04T15-38-37/work --seeds 5
```

Rerun a method from scratch (this one uses no LLM):

```bash
python -m speedruns.rerun --task reach --method scripted-jacobian
```

The `opus-*` methods call the `claude` CLI ([Claude Code](https://claude.com/claude-code)), so rerunning them needs it installed and logged in. Your own method can call any LLM, or none.

## What you submit

A **method**, not a result: code, prompts and one command. We rerun it from scratch on our machine, with no human in the loop, and the rerun is the result. People write the method; the method does the rest (calls LLMs, writes code, builds simulations, trains).

## Two tables

1. **Per task.** Tuning a method to one task is allowed.
2. **General.** One method, unchanged, runs on every task plus hidden tasks we do not publish. Ranked by average score. This table catches methods overfit to one task.

## Columns

Ranked by **score** (success rate on 100 fixed seeds). The other columns are shown and sortable; a column that does not apply to a method shows "—".

| Column | Meaning |
|---|---|
| Score | success rate, normal eval |
| Surprise score | success rate on hidden surprises (heavier mass, weak joint, push, moving goal) |
| Time | wall-clock of our rerun, task received → policy frozen |
| Price | LLM tokens × list price |
| Compute | CPU or GPU seconds used for training and simulation |
| LLM(s) | e.g. Claude Opus 5.5, GPT-5.6 |
| Method tags | program / train / drive / weights / mix |
| Data | env steps and demos used |
| Latency | ms per action at run time |
| What changed | one line vs the previous best, and what it teaches |

## Tasks (MuJoCo + Gymnasium, all run on a laptop CPU)

Current records: [RECORDS.md](RECORDS.md). Why these tasks, and the criteria for a good community speedrun: [CRITERIA.md](CRITERIA.md).

| Task | Env | Success in one episode | Best so far (score on 100 eval seeds) |
|---|---|---|---|
| Reach | Reacher-v5 | fingertip within 2 cm of the target at the last step | 100%: opus-program-fast in 20.7 s; race on time |
| Walk | Hopper-v5 | 2 m forward in 1,000 steps without falling | 100%: opus-train in 286.5 s (program methods 0%); race on time |
| Reach-fault | Reacher-v5, 10 targets, hidden joint fault | last 3 of 10 targets hit within 2 cm | Opus 50%; human-written adaptive 100% |
| Kitchen | FrankaKitchen-v1 (Gymnasium-Robotics), Franka Panda arm | 4 chores named per episode (of 7) done within 400 steps (32 s), random start | 7%: opus-program (50% of chores done) |
| Slide | FetchSlide-v4 (Gymnasium-Robotics), Fetch arm | puck within 5 cm of a goal out of reach at the last of 50 steps (2 s) | 18%: opus-program-fast |
| Ant | Ant-v5 | 10 m forward in 1,000 steps (50 s) without flipping | 22%: opus-program-fast |
| Hand | HandManipulateBlockRotateZ-v1 (Gymnasium-Robotics), Shadow hand | block within 0.1 rad of a random target angle about z at the last of 100 steps (4 s) | 4%: zero (doing nothing); opus-program-fast 2% |
| Balance | InvertedDoublePendulum-v5 | upright for 1,000 steps | not built |

**Reach** (`--task reach`). A 2-joint planar arm puts its fingertip on one random target within 50 steps (1 s); success is
the fingertip within 2 cm at the last step. A Jacobian-transpose PD controller solves it, so it only checks that a
method works at all.

**Walk** (`--task walk`). The MuJoCo hopper (3 joints, 11 observations) must end its 1,000-step (8 s) episode
at least 2 m ahead of its start without ever falling (Gymnasium's "unhealthy" test: torso below 0.7 m or tilted 0.2 rad).
Hopping is an underactuated contact problem with no simple closed-form controller, so it separates writing a
controller from training one. The 2 m threshold (0.25 m/s average) asks for steady forward hopping for the whole
episode: standing still for 8 s does not count and neither does a fast dive that falls. Success needs the
whole episode, so the task's env wrapper records the start x and any fall (`episode_success(env, obs)`).

**Reach-fault** (`--task reach-fault`). The Reacher arm reaches 10 random targets in a row, 500 steps (10 s) each,
5,000 steps (100 s) in all. At a random step between 500 and 1,500 one joint breaks for the rest of the episode:
its torque is either reversed or weakened to 30% (joint, kind and step drawn from the seed). The task text given
to methods does not mention it; the env wrapper applies it on every seed, design and eval alike, so a method that
tests on design seeds meets it without being told. Success: the fingertip within 2 cm at the end of targets 8, 9
and 10. A plain PD controller survives the weak joint and fails every reversed one (about 50%); a controller
that adapts to the reversed sign scores 100% (the `scripted-adaptive` reference, written knowing the fault).
The long episode leaves room for a method that calls an LLM after the fault (20-60 s of simulated time per call).

**Kitchen** (`--task kitchen`). A 7-joint Franka Panda arm with a gripper in a kitchen: oven with 4 burner knobs,
light switch, sliding cabinet, hinged cabinet, microwave, kettle. Each seed names 4 of 7 chores (open the
microwave, put the kettle on the back burner, flip the light switch, ...) in a random order; the robot must finish
all 4, in any order, within 400 steps of 0.08 s (32 s). Actions are 9 joint velocities. The observation is the
robot's joints plus every object's joint state (59 floats) and the chore names. Version 2 randomizes the start
per seed: arm pose ±0.1 rad per joint, kettle ±4 cm, and each door, knob and switch has a 50% chance to start
partly moved toward its goal. So a method cannot tune one fixed scene; v1 runs (same start every seed) do not compare. Results also show progress, the mean fraction of chores done. This is the
first multi-step task: an LLM can plan the chore order and pick a skill per chore, while fine control is a
program or a trained network. Needs `pip install gymnasium-robotics` (1.4.2); `tasks/kitchen/compat.py`
fixes its joint-type check for mujoco 4.x without editing site-packages. Physics runs at a 0.004 s timestep x 20
substeps (library default 0.002 s x 40; same 0.08 s control step), so 100 eval episodes take at most 18 s.

**Slide** (`--task slide`). The Fetch arm, gripper locked, must hit a puck so it slides across a low-friction table and
stops within 5 cm of a goal that is usually out of the arm's reach. The friction is not in the task text: a method finds it
by trying on design seeds. A hand-written push along the line to the goal (`scripted-slide`) scores 9%. Progress is
1 - final distance / starting distance.

**Ant** (`--task ant`). The four-legged MuJoCo Ant (8 joints, contact forces left out of the 27-float observation) must end
its 1,000-step (50 s) episode at least 10 m ahead without flipping (torso height outside [0.2, 1.0] m ends the episode).
The action order differs from the joint order in the observation; the task text says so. Progress is computed as for Walk.

**Hand** (`--task hand`). The Shadow Dexterous Hand (20 actuators) must turn a 5 cm cube on its palm about the vertical
axis to a random target angle within 0.1 rad, at the last of 100 steps (4 s). Doing nothing scores 4% (the target is
sometimes near the start angle). Progress is 1 - final angle / starting angle, and 0 if the cube falls off the palm.

Harder tasks come later (dish loading in LIBERO or RoboCasa).

Tasks that need the episode history to judge success set `TASK_ENV_FILE = True`; rerun.py then puts
`task_env.py` in the method's working folder, so `from task_env import make_env` builds the task's env
(including its wrapper) from train.py or policy.py.

## Recommended methods (not required)

| Method | What the LLM does |
|---|---|
| Program | writes a fixed controller |
| Train | writes the reward and training setup, or runs its own research loop; a policy trains on the CPU |
| Drive | picks actions while the robot runs; the sim clock keeps moving while it thinks |
| Weights | writes or edits the policy network's weights directly |
| Mix | any combination |

## Methods in this repo

| Method | Tags | What it does |
|---|---|---|
| zero | baseline, human-written | does nothing (all-zero action); the floor on every task |
| scripted-jacobian | program, human-written | Jacobian-transpose PD on the fingertip error; reach tasks only |
| scripted-slide | program, human-written | moves behind the puck, pushes along the line to the goal; ignores friction |
| scripted-adaptive | program, human-written | scripted-jacobian plus an online estimate of each joint's torque sign; written knowing the reach-fault fault |
| opus-program | program | Opus writes policy.py; checked on 20 design seeds; up to 2 rewrites from the score |
| opus-program-fast | program | Opus at `--effort low` writes a policy.py of at most 150 lines (no learning, no search in setup); checked on 10 design seeds; rewrites until 60 s have passed |
| opus-train | train | Opus writes train.py (300 s training cap); the trained network is the policy; up to 2 rewrites from the log and score |
| opus-train-long | train | opus-train with a 600 s training cap |
| opus-drive | drive | Opus picks every action at run time; no setup |
| opus-mix | mix, program | opus-program's controller plus a progress signal; at run time, when progress stalls, Opus gets the recent (action, observation change) history and the running code and rewrites the controller (at most 3 times per episode; each episode starts from the original) |

## What the tables answer

Per task: which method and which LLM score best. The best score wins; ties go to the shorter time. A low score on a task is a result too.

## Rules

- All LLM transcripts are saved with each rerun.
- Eval seeds are public; the surprise set and the hidden tasks are not.
- **Surprise score:** after the normal eval, rerun.py runs the same policy (not set up again) on each hidden
  variant of the task, 25 eval seeds each, and averages. Variants change the physics (for Kitchen: heavier kettle,
  stiffer doors, a weaker arm, low friction), never what the observation shows. They live in `speedruns/hidden/`,
  which is in .gitignore and kept private; a public checkout has no Surprise score.
- Every result records `task_version`; a change to a task's start, physics or success test bumps it.
- Methods come in as pull requests.

## Layout

```text
speedruns/
  README.md          these rules
  RECORDS.md         record tables (python -m speedruns.make_records)
  SPEED.md           how the tasks were made fast, and how to speed them up on your machine
  rerun.py           reruns a method from scratch: time, price, compute, eval
  eval.py            evaluates a policy folder on the eval seeds
  make_gif.py        records one episode of a policy as a GIF (gifs/<task>_<method>.gif)
  CRITERIA.md        what makes a good community speedrun; every task scored against it
  common.py          task loading, policy loading, real-time evaluation
  tasks/<task>/task.py     env, task text given to methods, seeds, success test
  methods/<name>/method.py one folder per submitted method
  runs/<task>/<method>/<date>/  results.json, transcripts.jsonl, work/ (policy and files)
```

## Submit a method

1. Add `speedruns/methods/<name>/method.py` with `META = {"tags": [...], "llms": [...]}` and `def run(task, workdir, llm)`. `run` gets the task (its text is `task.TEXT`), an empty folder and `llm(prompt, system="", model="opus")`; it must leave `policy.py` in the folder.
2. Run `python -m speedruns.rerun --task reach --method <name>` and include the run folder in the pull request.
3. We rerun it; our rerun goes into RECORDS.md.

**Real-time clock:** while `act()` runs, the simulation keeps stepping with the previous action. Slow policies (an LLM picking every action) lose those steps. `reset()` is on the clock too (the sim steps with zero action while it runs), and the time to import policy.py and run its `setup(llm)` is added to the method's Time, so work moved out of `run()` into the policy is still counted.
