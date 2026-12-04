# Making the tasks run fast

Notes for people and agents who run the speedruns on their own machine. Measured on an Apple M4 laptop CPU, one process, `nice -n 10`.

## Where the time goes

| Task | Env steps/s | 100 eval episodes | What dominates |
|---|---|---|---|
| Reach (Reacher-v5) | 17,594 | under 1 s | Python per step |
| Walk (Hopper-v5) | 9,279 | about 11 s | physics |
| Kitchen (FrankaKitchen-v1) | 2,145 (was 1,161) | at most 18 s (was 35 s) | physics, 85% before the changes below |

Profile before you change anything:

```bash
python -m cProfile -s tottime -m speedruns.eval --task kitchen --policy <folder> --seeds 10 | head -30
```

If `mj_step` is most of the time, change the physics. If Python is most of it, cut per-step work.

## What we changed in Kitchen

1. **Physics timestep 0.004 s × 20 substeps** instead of the library's 0.002 s × 40. The control step stays 0.08 s. 1.8× faster.
   - At rest the scene drifts exactly as with the default.
   - Under random arm motion the joints differ by up to 0.07 rad after 400 steps, so it is a slightly different simulation; the task text states the timestep.
   - 0.008 s × 10 is 3.0× faster but joints differ by up to 0.33 rad; not used.
2. **Read the robot joints directly.** Gymnasium-Robotics looks up the 9 robot joints by name every step (18 name lookups). In this model they are `qpos[0:9]` and `qvel[0:9]`. Same values (checked), about 10% less time per step. See `tasks/kitchen/compat.py`.
3. **No Gymnasium env checker** (`disable_env_checker=True`). It checks every observation.
4. **End the episode when the chores are done.** A policy that succeeds stops early, so 18 s is the worst case.

## LLM calls

Opus thinking time dominates a run, not the simulator. Through the claude CLI, an Opus call at the default effort wrote 45,000-60,000 output tokens (about 7,000 visible, the rest thinking) at about 105 tokens/s: 400-577 s per call. With `--effort low` (`llm(prompt, system, effort="low")`) a Kitchen call wrote 4,866 tokens in 52 s at $0.13. `opus-program-fast` uses it; full runs take 21-83 s:

| Task | opus-program (default effort) | opus-program-fast (low effort) |
|---|---|---|
| Reach | 26 s, 100% | 21 s, 100% |
| Kitchen | 1,524 s, 0% (v1) | 83 s, 0% (v2, 36% of chores) |

## Rules for a speedup

- **Keep the control step** (`DT`) the same; methods depend on it.
- **Check the change does not alter the task:** compare joint and object trajectories from the same seed and the same actions against the default physics, and check the scene at rest.
- **Write the change into the task text** if it changes the physics, so every method sees the same simulator.
- **A new physics setting is a new task version.** Old runs no longer compare; rerun them or mark them.

## More ideas, not done yet

| Idea | Expected gain | Catch |
|---|---|---|
| Run eval seeds in parallel processes | about N× on N cores | the real-time clock measures act() latency, and parallel processes slow each other; use it only with `--clock paused` or for design checks |
| MuJoCo MJX or MuJoCo Warp, many envs at once | 100-1000× for training | needs a GPU or JAX; Opus-written train.py must use it |
| Fewer solver iterations (`model.opt.iterations` 100 → 20) | 1.4× at 0.002 s, none at 0.004 s | contact accuracy |
| Fewer eval seeds | linear | Kitchen has only 35 distinct chore sets of 4 out of 7; 100 seeds repeat them with different noise |
| Render GIFs only when the record changes | no eval cost | — |
