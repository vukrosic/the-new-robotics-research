# Benchmarks

Scripts that fetch and connect public robot benchmarks to the harnesses in `harnesses/`. Nothing here is copied from the benchmarks. Nothing here has been run yet.

Each folder has:
- `get.sh` checks the GPU and free disk, clones the benchmark at a pinned tag or commit into `~/robot-benchmarks/` (set `BENCH_HOME` to change it), and prints the setup steps. It uses `set -euo pipefail`, never uses sudo, and asks before any clone or download that may be over 1 GB.
- `run.py` is a short stub adapter. It wraps the benchmark env in the same contract as `envs/` (`reset`, `step`, `success`, `describe`, `obs_to_text`), so `llm_every_step` and `llm_writes_code` can drive it. It does a dry run unless you pass `--go`. The TODOs mark what still has to be filled in.

Shared code: `_lib.sh` (GPU, disk, confirm, pinned clone) and `adapter.py` (the `BenchEnv` base class and `run_harness`).

## Table

Repos, licenses, pins and task counts were checked on 2 December 2026.

| Benchmark | What it tests | Simulator | GPU need | Tasks | Repo | License | README questions | State |
|---|---|---|---|---|---|---|---|---|
| [RoboDojo](robodojo/) | Generalist manipulation, sim and real; 5 groups: generalization, memory, long-horizon, precision, open | Isaac Sim 5.1 + Isaac Lab 2.3 | NVIDIA, 16 GB or more; 32 GB RAM; Ubuntu 22.04; ~300 GB disk | 42 sim + 18 real | https://github.com/RoboDojo-Benchmark/RoboDojo | MIT | 1, 5, 10, 11 | script ready, untested |
| [LIBERO](libero/) | Lifelong and multitask manipulation from language | robosuite (MuJoCo) | CPU works; GPU speeds up rendering | 130 in 4 suites | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT | 1, 5, 10, 12, 13 | script ready, untested |
| [ManiSkill3](maniskill3/) | Many manipulation tasks, GPU-parallel; state or image obs | SAPIEN | CPU sim works; GPU sim needs NVIDIA on Linux; Vulkan for rendering | many (see docs) | https://github.com/mani-skill/ManiSkill | Apache-2.0 | 1, 3, 4, 12, 15 | script ready, untested |
| [RoboTwin 2.0](robotwin2/) | Dual-arm manipulation with strong domain randomization | SAPIEN | NVIDIA GPU (VRAM not stated upstream) | 50 | https://github.com/RoboTwin-Platform/RoboTwin | MIT | 1, 9, 12, 15 | script ready, untested |
| [SimplerEnv](simplerenv/) | Real-to-sim evaluation of real-robot policies (Google Robot, WidowX) | SAPIEN (ManiSkill2 real2sim) | NVIDIA GPU required, RTX best | Google Robot and Bridge task sets | https://github.com/simpler-env/SimplerEnv | MIT | 10, 11 | script ready, untested |
| [Meta-World](metaworld/) | Multi-task and meta-RL manipulation | MuJoCo | CPU | 50 | https://github.com/Farama-Foundation/Metaworld | MIT | 1, 7, 8, 12, 14 | script ready, untested |
| [CALVIN](calvin/) | Long-horizon language-conditioned tasks chained in a row | PyBullet | CPU works; GPU for EGL rendering and training | 34 (count from the paper, not re-checked) | https://github.com/mees/calvin | MIT | 1, 6, 10 | script ready, untested |
| [RoboCasa](robocasa/) | Everyday kitchen tasks, mobile manipulation | robosuite (MuJoCo) | CPU works; ~10 GB assets | 365 | https://github.com/robocasa/robocasa | MIT | 3, 10, 11 | script ready, untested |
| [Kinetix](kinetix/) | 2D physics control; one goal (green touches blue, not red) across many levels | Jax2D (JAX) | CPU | hand-made levels (s, m, l) plus procedural | https://github.com/FLAIROx/Kinetix | MIT | 8, 14, 16 | script ready, untested |

Pins: RoboDojo main `87c8315` (2026-12-01; tag v1.1 exists), LIBERO master `8f1084e` (2025-03-15; no tags), ManiSkill `v3.0.1`, RoboTwin main `1170211` (2026-12-01), SimplerEnv main `eddb569` (2026-09-30; no tags), Meta-World `v3.1.2`, CALVIN main `fa03f01` (2025-09-08; no tags), RoboCasa main `e1e5355` (2026-11-28), Kinetix `v3.0.2`. Override with `REF=<tag or commit> bash get.sh`.

## Dropped or partial

- **LIBERO-Dynamic** (arXiv 2610.24579). The paper is real: a dynamic version of all 40 LIBERO tasks with moving objects, where the world keeps moving during inference. No code link was found on arXiv or by search, so it has no folder. When the code is out, it is the main benchmark for questions 2, 16 and 17. Until then, `libero/run.py` runs plain LIBERO. Code URL to verify.
- The other 9 candidates were all verified and each has a folder.

## Notes on RoboDojo

- The official leaderboard (https://robodojo-benchmark.com/LeaderBoard) is run by a non-profit group (press coverage names it AI MMLab Club), not by Anthropic. On 2 Dec 2026 its Sim board listed Fable 5.2 as an unranked agent entry contributed by Anthropic, at 64.90 (Anthropic's own harness), above the top-ranked VLA Era0 at 43.80. Agent entries are not ranked against models. Press coverage also names the Q0-Preview agent (Qoo Tech) at 68.87% task success; check the live page before quoting numbers.
- RoboDojo pauses physics while the policy thinks. It cannot test question 16 as is.
- LLM harnesses do not need RoboDojo's training data (64 GB to 4.5 TB). `get.sh` never downloads it.

## How an adapter connects to a harness

1. The benchmark env sits inside a `BenchEnv` subclass (`adapter.py`).
2. `obs_to_text` keeps numbers (robot state, object poses when the benchmark exposes them) and replaces images with their shape. Benchmarks that give only images (RoboDojo, RoboTwin, SimplerEnv) need an image-reading harness first. That is a TODO.
3. The current harnesses send `(vx, vy)`. `map_action` puts them on the end effector's x and y and holds the rest at zero. A harness that sends the full 7-D action, or calls skills (`llm_calls_tools`), is a TODO.
4. `run_harness(env, "llm_writes_code", "claude_cli", episodes)` then runs it like `harnesses/run.py`. You use your own agent and account.
5. RoboDojo, RoboTwin and CALVIN call the policy rather than exposing a step loop. For those, the stub puts the LLM inside the policy hook (`get_action`, `policy_step`, `LLMCustomModel`).
