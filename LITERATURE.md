# Literature

Grouped by the rows of [AREAS.md](AREAS.md). One line each: what it shows, then what it leaves open. arXiv ids are given only where our notes have them; add missing ids in a PR.

## LLMs controlling robots (the new side)

- **Code as Policies** (Liang et al., Google, 2022, arXiv 2209.07753). Shows: an LLM can write Python that calls robot APIs (`find object`, `move to`, `grasp`) with no robot training. Leaves open: how this compares with trained policies as demonstrations grow.
- **Butter-Bench** (Andon Labs, Oct 2025, arXiv 2510.21860). Shows: LLMs driving a robot vacuum on a fetch task reach at most 40% against 95% for humans; the robotics-tuned model scored below plain Gemini 2.5 Pro. Leaves open: whether the newer models close the gap on long tasks.
- **Project Fetch: Phase two** (Anthropic, June 2026, anthropic.com/news/project-fetch-phase-two). Shows: Claude Opus 4.7 alone programmed a robot dog about 20 times faster than the best human team the year before. Leaves open: precise handling; moving the ball precisely still failed.
- **How Claude performs on robotics tasks** (Anthropic, July 2026, anthropic.com/research/claude-plays-robotics). Shows: balancing a robot dog needs about 83 decisions per second while LLMs make 0.2–0.4; raw joint commands reach 0–5.5% full-task success on LIBERO. Leaves open: which harness removes the speed limit.
- **The Bitter Lesson Comes to Robotics** (Oct 2026, arXiv 2610.25287). Shows: 9 frontier models sending direct arm commands on 6 real tasks doubled performance every 53.9 days, July to October 2026. Leaves open: whether the trend holds past 4 months and 6 tasks; the paper says models are not yet precise or fast enough for practical use.
- **Astranomy** (NVIDIA Seattle Robotics Lab, Oct 2026, research.nvidia.com/labs/srl/projects/astranomy). Shows: GPT-6 Astra in a Codex session that writes and runs code scored 74.8%, against 66.3% with raw arm commands and 28.0% for π0.5. Leaves open: real robots; simulation only, 5 runs per task.
- **On Agentic Manipulation Policies (AMP1)** (Apple, Nov 2026, arXiv 2611.09892). Shows: an LLM agent with no demos scored 85.6% on RoboLab-120 against 49.2% for π0.5 and 42.9% for FLUX 3 Action, and 104 of 108 real trials. Leaves open: tasks that need fast reactions or sub-millimeter precision.
- **A Controlled Study of Models, Skills, Feedback, and Curriculum in Agentic Robotics** (arXiv 2611.09030). Shows: 631 configurations and 28K agent rollouts varying model, skill priors, feedback and curriculum. Leaves open: a comparison against learned policies across demo counts.

## VLA models

- **AMP1** (arXiv 2611.09892) and **Astranomy**: see above. Both put an LLM agent above π0.5 in simulation.
- **Dex-S0** (Amazon FAR, Nov 2026, arXiv 2611.38281). Shows: GPT-6 Astra and Claude Opus 5.5 go from 3% to 63% on precision and tool tasks once they steer a learned hand controller. Leaves open: which trained controller works best as the tool, and how small it can be.

## World action models

- **AMP1** (arXiv 2611.09892). Shows: the LLM agent beat the best world action model (FLUX 3 Action, 42.9%) on RoboLab-120. Leaves open: whether a world action model helps as a predictor inside an LLM harness.

## Reinforcement learning

- **How Claude performs on robotics tasks** (Anthropic, July 2026): see above. The speed gap is the main case for fast trained controllers.
- **From Robot-Use To Robot-Dev Agents** (UC Berkeley + CMU, cleo.blog). Shows: an LLM builds a simulation, makes training data and trains a small model that then drives the robot (air hockey at 1× speed; about 0.3 s per pickup against 74 s for Astra driving). Leaves open: soft objects such as rope, paper and shoelaces.
- **Eureka** (arXiv 2310.12931). Shows: an LLM writes reward code for RL and beats rewards written by experts on many tasks. Leaves open: whether an LLM can beat a standard training recipe end to end on the same demonstrations (README question 12).

## Imitation learning

- **Pixel Code Policy** (arXiv 2611.40331, 30 Nov 2026). Shows: a coding agent writes non-neural visuomotor programs from dozens of demos; they run in under 19 ms on a CPU and beat the compared neural policies on 50 RoboTwin 2.0 tasks and 15 real tasks. Leaves open: one demo budget per task, no demo-count sweep, no list of tasks where code fails.
- **Poke & Wiggle** leaderboard. Shows: Fable 5.2 code from 10 demos reached 65%, against 37% for the best end-to-end policy on 300 demos (real robot, 10 tasks). Leaves open: where the two curves cross.
- **Demonstration-Free Robotic Control via LLM Agents** (arXiv 2601.20334). Shows: with zero demos, an LLM agent approaches VLAs trained on 100 demos or fewer. Leaves open: what happens as demos grow past 100.
- **Data Scaling Laws in Imitation Learning** (Lin et al. 2024, arXiv id to add). Shows: how imitation success scales with demo count. Leaves open: the comparison with code policies.
- **Imitation Policies Learn a Proprioceptive Anchor** (arXiv 2611.17658). Shows: a predictive law for the cost of perception noise. Leaves open: whether code policies pay the same cost.

## Diffusion policies and action heads

- **PRISM** (arXiv 2610.14704, Oct 2026). Shows: one cause of precision loss in flow matching ("flow-time starvation") at VLA scale, with one fix. Leaves open: how much of the failure this cause explains next to other causes.
- **Beyond Reconstruction: What Matters in Action Tokenization** (arXiv 2610.09170). Shows: a breakdown of one-step token error. Leaves open: the effect on closed-loop precision.
- **PACE** (arXiv 2610.16308). Cites ManipulationNet results: vision-only ACT drops from 30% at 3 mm clearance to 0% at 0.1 mm. Leaves open: which part of the policy causes the drop.
- **ReAT** (residual tokens, arXiv 2610.13093). An action head to compare in track 4.
- **Peg-in-Bench** (arXiv 2609.00906) and **InsertAnything** (arXiv 2609.24511). Show: success across clearances. Leave open: which part of the policy causes the error.

## Sim-to-real transfer

- **A Survey of Robotic Navigation and Manipulation with Physics Simulators** (arXiv 2505.01458). Shows: contact and friction matter most for manipulation; lists friction, mass and timestep to check. Leaves open: a measured ranking.
- **The Reality Gap in Robotics** (arXiv 2510.20808). Shows: defines the gap as the task-metric drop for the same policy and lists causes. Leaves open: a per-cause measurement.
- **Robot Policy Evaluation for Sim-to-Real Transfer** (arXiv 2508.11117). Shows: 24–30% drops from contact, visual and dynamics mismatches combined. Leaves open: which single mismatch matters most.
- **Beyond Binary** (arXiv 2605.28812). Shows: sensor delay is critical for dynamic tasks. Leaves open: how it ranks against physics errors.

## Motion planning

- **Code as Policies** (arXiv 2209.07753): the LLM calls `move to` as an API. Leaves open: whether a planner tool still beats the LLM's own motion code with today's models.

## Task planning

- **AMP1** (arXiv 2611.09892): the agent plans and writes its own skills.
- **Butter-Bench** (arXiv 2510.21860): long multi-step tasks are far from human level. Leaves open: whether this holds after November 2026.

## Grasp prediction

- **AMP1** (arXiv 2611.09892). Shows: the agent was given no grasp or place skills and wrote its own. Leaves open: whether a grasp model as a tool would still help on hard objects.

## Robot foundation models

- **GR00T 2 whitepaper** (NVIDIA, Nov 2026, research.nvidia.com/labs/gear/gr00t-2). Shows: an LLM agent on top of the trained model raised real assembly from 84 / 71 / 78 to 98 / 97 / 97 successes out of 100. Leaves open: whether a smaller controller under the LLM would do the same.

## Across areas: latency (track 2)

- **RoboLiveMem** (arXiv 2611.30047, Nov 2026). Shows: success drops from 97% with the world frozen while the model thinks to 50% when it keeps moving; Claude Opus 5.5 drops from 100% to 44%. Leaves open: which harness keeps the frozen-world score.
- **LIBERO-Dynamic** (arXiv 2610.24579). Shows: 40 LIBERO tasks with moving objects at 3 speeds, with the world advancing during inference; compares execution methods for 6 fixed checkpoints. Leaves open: a sweep over model size.
- **The Speedup Paradox** (arXiv 2606.28529, CoRL 2026). Shows: making a policy lighter has a non-monotonic effect on dynamic tasks. Leaves open: parameter count trained from scratch (they quantize and prune one model).
- **Real-Time Chunking** (arXiv 2506.07339). Shows: a sweep of inference delay for one model on 12 dynamic tasks. Leaves open: other model sizes.
- **Reflex First, Reflect Later** (arXiv 2506.07223). Shows: LLM-agent inference time turned into simulator frames. Leaves open: robot manipulation tasks.
- **System Switch** (arXiv 2610.09683), **Fast-in-Slow** and **NebulaVLA** (arXiv ids to add). Show: slow and fast models combined, with the switching rate gated or set by hand. Leave open: a systematic study of planner call frequency.

## Across areas: memory (track 5)

- **MIKASA-Robo** (arXiv 2502.10550), **RoboMME** (arXiv 2603.04639), **RMBench** (arXiv 2603.01229), **RoboMemArena** (arXiv 2605.10921), **MEMOBench** (arXiv 2609.07047), **MomentMem** (arXiv 2611.26745), **Memory Retrieval in Visuomotor Policies** (arXiv 2606.25136), **Temporal Flow Policy** (arXiv 2610.20524). Show: memory suites and methods, mostly on GPU simulators with one score per task. Leave open: delay and distractor count as continuous knobs, and a suite that runs in seconds on a CPU.

## Already covered elsewhere, so not a track here

- Forgetting old skills in continual learning: **Memory Anchors** (arXiv 2608.26545) and **Near-Zero Forgetting Is Not Enough** (arXiv 2611.31511).
- Turning failures into new training scenes: **FCTS** (arXiv 2610.22619), **RoboRSI** (arXiv 2610.12424), **RoboCoEvo** (arXiv 2611.19081), and the controlled agentic study (arXiv 2611.09030).
- Success vs number of objects: **DOCIR** (arXiv 2503.11565) and **SlotVLA** (arXiv 2511.06754).
