# Question 10

Group C. Older robotics methods as tools. State: `llm_calls_tools` is ready; its `skill` tool is the hand-written controller standing in for a trained skill.

## Question
If the LLM can call a VLA with commands like "pick up the red block", does it beat both the LLM alone and the VLA alone?

## Why it matters
This decides whether trained robot models keep a role under an LLM. No published work compares all three on one task.

## Known work
AMP1 (arXiv 2611.09892): LLM agent 85.6% vs best VLA 49.2%; GR00T 2 puts an LLM agent on top of a trained model. Neither compares LLM + VLA against both alone on one task

## Setup
- Envs: `push` with several blocks (from question 3), `peg_slot` (new).
- Stand-in for a VLA: a small trained skill (behaviour cloning) that takes a command such as "push block 2 to its goal".
- Arms: LLM alone (`llm_writes_code`), skill alone, LLM calling the skill (`llm_calls_tools`).

## What to measure
- Success rate per arm.
- LLM calls and usd per success.
- Skill calls per episode.

## What would answer it
- LLM + skill beats both alone: trained skills are worth keeping as tools.
- LLM alone matches LLM + skill: the trained skill adds nothing at this scale.

## Start today
```bash
# LLM + skill
python -m harnesses.run --env peg_slot --env-kw clearance=0.005 --harness llm_calls_tools \
    --backend claude_cli --model haiku --tools move_to,hold,skill --episodes 5
# LLM alone (same harness, no skill) and skill alone
python -m harnesses.run --env peg_slot --env-kw clearance=0.005 --harness llm_calls_tools \
    --backend claude_cli --model haiku --tools move_to,hold --episodes 5
python -m harnesses.run --env peg_slot --env-kw clearance=0.005 --harness scripted --episodes 20
```

## Needs
- A small command-conditioned trained skill to replace the hand-written stand-in (`SKILLS` in `harnesses/llm_calls_tools.py`).

## Public benchmark to scale up later
SimplerEnv: it evaluates trained robot policies, which can serve as the VLA tool.

## Baseline
The two single arms: LLM alone and the skill alone.
