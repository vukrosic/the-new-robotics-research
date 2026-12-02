# The 10 old research areas

These verdicts are starting guesses to argue with. Each row names the test that would change it. If you run that test, open a PR that changes the row and links the result.

Verdicts:
- **replaced**: an LLM does this job directly, with no separate trained model;
- **becomes a tool**: the method still exists, but an LLM calls it;
- **still needed**: LLMs do not do this job yet;
- **unknown**: no evidence either way yet.

| Area | Verdict | Why | Evidence | Test that would change the verdict | Track |
|---|---|---|---|---|---|
| VLA models | becomes a tool | LLM agents beat the best VLA on benchmarks, but a trained controller under the LLM still lifts precision tasks. | AMP1 (arXiv 2611.09892): 85.6% vs 49.2% for π0.5; Astranomy (NVIDIA, Oct 2026): 74.8% vs 28.0%; Dex-S0 (arXiv 2611.38281): 3% to 63% with a learned hand controller | `llm_calls_tools` with a VLA tool vs `llm_writes_code` alone: if the tool adds nothing on precision tasks, the verdict becomes "replaced" | planned harness `llm_calls_tools`; track 4 |
| World action models | replaced | The same LLM agents that beat VLAs also beat the best world action model on RoboLab-120. | AMP1 (arXiv 2611.09892): 85.6% vs 42.9% for FLUX 3 Action | A world action model used as a predictor inside an LLM harness beats the harness without it on `moving_target` | track 2 |
| Reinforcement learning | still needed | Fast dynamic control needs far more decisions per second than an LLM makes, and RL trains small fast controllers. | Anthropic, "How Claude performs on robotics tasks" (July 2026): balancing a robot dog needs about 83 decisions per second, LLMs make 0.2–0.4; robot-dev agents (cleo.blog) train a small model that runs at about 45 ms per step | LLM-written code matches an RL policy on a dynamic task at full world speed: then "becomes a tool" (the LLM uses RL to build controllers) | track 2 |
| Imitation learning | unknown | Code written by an LLM from 10 demos beat policies trained on 300, but no study measures where the two curves cross. | Poke & Wiggle: 65% vs 37%; Pixel Code Policy (arXiv 2611.40331); Demonstration-Free Robotic Control (arXiv 2601.20334) | Question 12 baseline crossover (behaviour cloning matches Haiku code at 100 demos on push): no crossover up to 100 demos means "replaced" for that task type; an early crossover means "still needed" | track 12 |
| Diffusion policies | becomes a tool | They are one candidate for the small fast controller an LLM steers, not the top-level policy. | PRISM (arXiv 2610.14704); PACE (arXiv 2610.16308): vision-only ACT drops from 30% at 3 mm to 0% at 0.1 mm | LLM-written code matches a diffusion or flow head at tight clearance: then "replaced" | tracks 12, 4 |
| Sim-to-real transfer | still needed | Policies, coded or trained, still meet wrong physics, and soft objects are still hard to simulate. | The Reality Gap in Robotics (arXiv 2510.20808); Robot Policy Evaluation for Sim-to-Real Transfer (arXiv 2508.11117): 24–30% drops; cleo.blog limitations: rope, paper, shoelaces | LLM-written code holds its success under physics shifts that break learned policies: then the problem gets smaller for code policies | track 3 |
| Motion planning | becomes a tool | LLMs call planners through APIs such as `move_to` instead of replacing them. | Code as Policies (arXiv 2209.07753) | `llm_calls_tools` with and without a motion planner tool: if the LLM's own code does as well, "replaced" | planned harness `llm_calls_tools` |
| Task planning | replaced | The LLM makes the plan and then calls skills. | AMP1 (arXiv 2611.09892); Butter-Bench (arXiv 2510.21860) shows long tasks are not solved: best model 40%, humans 95% | A classical task planner beats the LLM on long multi-step tasks | none yet |
| Grasp prediction | becomes a tool | A grasp model is a natural tool, but AMP1 gave its agent no grasp skills and the agent wrote its own, which points to "replaced". | AMP1 (arXiv 2611.09892): 104 of 108 real trials with self-written skills | `llm_calls_tools` with a grasp tool vs the agent writing its own grasp code | planned harness `llm_calls_tools`; track 4 |
| Robot foundation models | becomes a tool | An LLM agent on top of a trained robot model raised real assembly success. | GR00T 2 whitepaper (NVIDIA, Nov 2026): 84 / 71 / 78 to 98 / 97 / 97 out of 100 | `llm_brain_small_controller` with a plain small controller matches one with a foundation model under it | planned harness `llm_brain_small_controller` |

Two topics do not fit one row and sit across several: latency (track 2) and memory (track 5). See [LITERATURE.md](LITERATURE.md).
