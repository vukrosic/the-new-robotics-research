# Track 1 open directions

All open. Open an issue with the direction's name before you start, so two people do not do the same one.

1. **Harder cells until code breaks.** Push the grid further: 8 blocks, two knocks, a knock while a block is half way in, a target faster than the robot (speed 1.2). Report the first cell where `llm_writes_code` falls below `llm_every_step`.
2. **Hidden rules.** Change something the task text does not mention (friction, a slippery block, a goal that drifts). Code written once cannot read about it; an LLM that keeps watching can see it. Does that flip the result?
3. **Faster decisions.** Rerun `llm_every_step` with `--decide-every 10` and 5. How much success does each halving buy, and what does it cost per success?
4. **Code that asks for help.** Let the code return a "stuck" flag that triggers one LLM call, which may rewrite the code. Does that beat both ways per dollar? (README question 6.)
5. **More rewrites.** Allow 3 rewrites with episode summaries instead of 1. On which cells does the extra feedback matter?
6. **Bigger models.** Rerun the grid with Sonnet, Opus or another agent's CLI through `--backend command`. Does a stronger model move the first failing cell?
7. **More every-step episodes.** v0 runs 2 every-step episodes per cell to save calls. Run 10 on the cells where the two ways are close.
8. **Delay.** Add `delay_steps` to `moving_target` (already in the env) and find the delay where code written once with prediction still wins.
