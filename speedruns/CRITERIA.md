# What makes a good community speedrun

A speedrun is worth posting to a community when a stranger can read one sentence, try an idea that evening, and see their name on the table. These are the criteria we check before adding a task.

| # | Criterion | Test |
|---|---|---|
| 1 | One number to beat | Score = success rate on 100 fixed eval seeds. Ties go to the shorter time. |
| 2 | Room at the top | The best score is well below 100%. A task at 100% only races on time. |
| 3 | First step is easy | A simple idea beats the do-nothing floor. The progress column gives partial credit, so a first try shows up as a number. |
| 4 | Fast to try | 100 eval episodes take under 30 s on a laptop CPU. Training, if any, takes minutes. No GPU. |
| 5 | Free to enter | `pip install -r requirements.txt`. Any LLM or none; no paid API needed. |
| 6 | Hard to cheat | We rerun every method from scratch. Eval seeds are never used for design. Each task is versioned. Hidden surprise variants are scored but not published. |
| 7 | One file to submit | `speedruns/methods/<name>/method.py`, as a pull request. |
| 8 | Looks good | Every run can be turned into a GIF (`python -m speedruns.make_gif`) that people can post. |
| 9 | Several ways can win | Program, Train, Drive, Edit weights and mixes each have a plausible path. The winner is not known in advance, and whichever way wins teaches something for the paper. |
| 10 | One sentence | A non-expert gets the task from one line. |
| 11 | Known robot | A benchmark robot people recognize: Fetch, Ant, Shadow hand, Franka. |

## The tasks against the criteria

The floor is the `zero` method, which does nothing. The first try is `opus-program-fast`: Opus writes one controller in under a minute. All numbers come from 100 eval seeds and are dated 2026-12-04.

| Task | One sentence | Floor | First try | Best | 100 episodes | Verdict |
|---|---|---|---|---|---|---|
| **Kitchen** | A robot arm does 4 named kitchen chores in 32 s | — | 0% | 7% | ≤18 s | **Main competition.** Multi-step, room at the top, every way is plausible. |
| **Slide** | Hit a puck so it slides to a spot the arm can't reach | 0% | 18% | 18% | 2 s | **New.** The friction is not given, so the robot has to work it out by trying. |
| **Ant** | A four-legged robot walks 10 m in 50 s without flipping | 0% | 22% | 22% | ≤12 s | **New.** The classic locomotion benchmark. Here written code already scores, unlike on Walk. |
| **Hand** | A robot hand turns a block in its palm to a target angle | 4% | 2% | 4% | 5 s | **New, the hardest.** The first try is below the floor. |
| Reach-fault | An arm reaches 10 targets while one joint secretly breaks | — | 50% | 100% (human) | 16 s | Surprise task. Human-written code already scores 100%. |
| Walk | A one-legged hopper hops 2 m without falling | — | 0% (program) | 100% (train) | ≤5 s | Shows the two ways differ. Now a race on time. |
| Reach | An arm touches a target | — | 100% | 100% | <1 s | Warm-up only. Checks that a method runs. |

## Candidates we tested and dropped

| Candidate | Why not |
|---|---|
| Fetch pick-and-place | A 25-line hand-written script scores 100%, so there is no room at the top. |
| Fetch push | The same idea as Slide but easier: the puck stays in reach. |
| Shadow hand egg | Same as Hand, with a harder object. Can come back after a Hand record above 50%. |
| Adroit door | Its strength is the human demonstrations, but they need a separate dataset download. |
| AntMaze, PointMaze | They do not run with mujoco 4.1 in gymnasium-robotics 1.4.2 (the env has no `dt`). |

## How to post them

Lead with Kitchen; Slide, Ant and Hand are side quests. A post per task:

1. the one-sentence task;
2. the GIF;
3. the current record;
4. the command to enter.

GIFs: `speedruns/gifs/<task>_<method>.gif`.
