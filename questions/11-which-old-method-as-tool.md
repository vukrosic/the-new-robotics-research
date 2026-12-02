# Question 11

Group C. Older robotics methods as tools. State: `llm_calls_tools` is ready with `move_to` (motion planner stand-in), `hold` and `skill`; the other tools are not built.

## Question
Of the older methods (VLA, grasp model, motion planner, RL skill), which one helps an LLM most as a tool, and on which tasks?

## Why it matters
Labs need to know which old components to keep. The answer may differ by task, for example precision versus speed.

## Known work
Dex-S0 (arXiv 2611.38281): 3% to 63% on precision tasks once an LLM steers a learned hand controller

## Setup
- Envs: `peg_slot` (precision), `catch_ball` and `balance_pole` (speed), `hidden_goal` (search); all new.
- Tools: a small trained skill, a motion planner (for example straight-line plus slot alignment), a small RL skill.
- Harness: `llm_calls_tools` with one tool at a time.

## What to measure
- Success rate per tool and env.
- Gain over the LLM with no tool.
- usd per success.

## What would answer it
- One tool helps most on every env: keep that method.
- Different tools help on different envs: report the tool per task type.

## Start today
```bash
python -m harnesses.run --env push --env-kw n_blocks=2 --harness llm_calls_tools \
    --backend claude_cli --model haiku --tools move_to,hold --episodes 5
python -m harnesses.run --env push --env-kw n_blocks=2 --harness llm_calls_tools \
    --backend claude_cli --model haiku --tools move_to,hold,skill --episodes 5
```

## Needs
- Small versions of the other tools for the 2D envs: a grasp or contact-point predictor, a trained RL skill. Add each to `TOOL_TEXT` and `make_tool` in `harnesses/llm_calls_tools.py`.

## Public benchmark to scale up later
RoboCasa: repeat with its kitchen tasks, which mix many skills.

## Baseline
LLM with no tool (`llm_writes_code`).
