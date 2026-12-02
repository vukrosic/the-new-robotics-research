# Baselines

The current best methods to compare the LLM harnesses against. Repos and Hugging Face ids were checked on 2 December 2026 against GitHub and the Hugging Face API. "URL to verify" means no public code was found. The same table is in [models.json](models.json).

Download a checkpoint (nothing is downloaded by default):

```bash
python baselines/get_model.py --list
python baselines/get_model.py smolvla --dry-run     # prints size, downloads nothing
python baselines/get_model.py octo-small            # asks first if over 1 GB
```

`get_model.py` needs `pip install -U huggingface_hub`. If it is missing, the script prints that command. It downloads only ids from `models.json`.

Parameter counts come from the Hugging Face API (safetensors count) where it reports one, else from the model card. "Storage" is the Hugging Face repo size, an upper bound on the download.

## 1. VLA and robot foundation models

| Name | What it is | Params | Repo | HF model id | License | Compute | Storage | Baseline for |
|---|---|---|---|---|---|---|---|---|
| π0 | VLA with a flow-matching action expert (Physical Intelligence). openpi serves its own checkpoints from `gs://openpi-assets`; the HF id is the LeRobot port | 3.5B | https://github.com/Physical-Intelligence/openpi | `lerobot/pi0_base` | code Apache-2.0; weights Gemma license | GPU, >8 GB for inference (openpi README) | 14 GB | 10, 11, 16 |
| π0.5 | π0 upgraded for open-world generalization | 3.6B | https://github.com/Physical-Intelligence/openpi | `lerobot/pi05_base` | code Apache-2.0; weights Gemma license | GPU, >8 GB | 14.5 GB | 10, 11, 16 |
| OpenVLA | 7B VLA trained on Open X-Embodiment | 7.5B | https://github.com/openvla/openvla | `openvla/openvla-7b` | MIT | GPU | 15 GB | 10, 11 |
| OpenVLA-OFT | OpenVLA with a faster fine-tuning recipe; this checkpoint covers four LIBERO suites | 7.5B | https://github.com/moojink/openvla-oft | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` | MIT | GPU | not checked | 1, 10, 11 |
| SmolVLA | Small VLA with a flow-matching action expert, in LeRobot | 450M | https://github.com/huggingface/lerobot | `lerobot/smolvla_base` | Apache-2.0 | GPU recommended; small enough to try on CPU | 1.8 GB | 10, 11, 16, 18 |
| GR00T N1.7 | NVIDIA VLA for humanoids and arms: VLM backbone plus diffusion-transformer action head | 3.1B | https://github.com/NVIDIA/Isaac-GR00T | `nvidia/GR00T-N1.7-3B` | code Apache-2.0; weights NVIDIA Open Model License | GPU | 13.4 GB | 10, 11 |
| GR00T N1.6 | Previous GR00T release (repo branch `n1d6`) | 3.3B | https://github.com/NVIDIA/Isaac-GR00T | `nvidia/GR00T-N1.6-3B` | weights NVIDIA OneWay Noncommercial (model card) | GPU | 6.6 GB | 10, 11 |
| Octo small | Transformer diffusion policy trained on Open X-Embodiment | 27M | https://github.com/octo-models/octo | `rail-berkeley/octo-small-1.5` | MIT | CPU possible, GPU faster (JAX) | 0.55 GB | 10, 11, 14, 18 |
| Octo base | Larger Octo | 93M | https://github.com/octo-models/octo | `rail-berkeley/octo-base-1.5` | MIT | CPU possible, GPU faster | 0.81 GB | 10, 11, 18 |
| RDT-1B | Robotics Diffusion Transformer for bimanual manipulation | 1B | https://github.com/thu-ml/RoboticsDiffusionTransformer | `robotics-diffusion-transformer/rdt-1b` | MIT | GPU | 9.8 GB | 10, 11 |
| RDT-170M | Small RDT | 170M | https://github.com/thu-ml/RoboticsDiffusionTransformer | `robotics-diffusion-transformer/rdt-170m` | MIT | GPU recommended | 0.67 GB | 10, 11, 18 |

GR00T 2 (the November 2026 whitepaper in LITERATURE.md) has no public checkpoint on Hugging Face that could be found. N1.7 is the newest one listed.

## 2. Small trained policies

LeRobot (https://github.com/huggingface/lerobot, Apache-2.0) trains ACT, Diffusion Policy, VQ-BeT, TDMPC, SmolVLA and π0 with one command. It is the standard recipe for question 12.

| Name | What it is | Params | Repo | HF model id | License | Compute | Storage | Baseline for |
|---|---|---|---|---|---|---|---|---|
| Diffusion Policy | Denoises action sequences; checkpoint trained on PushT | 263M | https://github.com/real-stanford/diffusion_policy | `lerobot/diffusion_pusht` | checkpoint Apache-2.0; original code MIT | CPU inference possible; GPU for training | 5.3 GB | 12, 13, 14, 18 |
| ACT | Action chunking transformer; checkpoint for ALOHA sim cube transfer | 52M | https://github.com/tonyzhaozh/act | `lerobot/act_aloha_sim_transfer_cube_human` | checkpoint Apache-2.0; original code MIT | CPU inference possible | 1.25 GB | 12, 13, 14, 18 |
| VQ-BeT | Vector-quantized behavior transformer; checkpoint trained on PushT | 40M | https://github.com/jayLEE0301/vq_bet_official | `lerobot/vqbet_pusht` | checkpoint Apache-2.0; original code MIT | CPU inference possible | 0.47 GB | 12, 13, 14 |
| Flow-matching policies | π0, π0.5 and SmolVLA above use flow-matching action heads. A small stand-alone flow-matching policy with a public checkpoint was not checked | - | - | - | - | - | - | 12, 18 |

These checkpoints are for their own tasks (PushT, ALOHA). For the repo's 2D envs, train the same architectures on our demos (track 1 already trains behaviour cloning).

## 3. LLM-as-controller methods

These use any LLM, so there is no checkpoint. They run on a CPU on our side; the simulators they use may need a GPU.

| Name | What it is | Repo | License | Compute | Baseline for |
|---|---|---|---|---|---|
| Code as Policies (arXiv 2209.07753) | LLM writes Python that calls perception and motion APIs. Same idea as `llm_writes_code` | https://github.com/google-research/google-research/tree/master/code_as_policies | Apache-2.0 | CPU (colabs) | 1, 2, 5, 9 |
| VoxPoser (arXiv 2307.05973) | LLM writes code that builds 3D value maps; a planner turns them into trajectories | https://github.com/huangwl18/VoxPoser | MIT | CPU; demo uses RLBench | 7, 9 |
| Eureka (arXiv 2310.12931) | LLM writes reward code; RL trains the policy | https://github.com/eureka-research/Eureka | MIT | GPU (Isaac Gym) | 12, 15 |
| AMP1 (arXiv 2611.09892) | LLM agent writes its own skills; 85.6% on RoboLab-120 vs 49.2% for the best VLA | https://github.com/apple-aiml-research/ml-amp | Apple custom license (see repo) | LLM plus simulator | 1, 10, 11 |
| Demonstration-Free Robotic Control (arXiv 2601.20334) | Zero-demo LLM agent close to VLAs trained on 100 demos or fewer | https://github.com/robiemusketeer/faea-sim | no LICENSE file found | LLM plus simulator | 12, 15 |
| Pixel Code Policy (arXiv 2611.40331) | Coding agent writes non-neural visuomotor programs from demos; beats neural policies on 50 RoboTwin 2.0 tasks | URL to verify | unknown | CPU (programs run in under 19 ms) | 1, 9, 12 |
| Astranomy (NVIDIA, Oct 2026) | Coding agent 74.8% vs raw arm commands 66.3% vs π0.5 28.0% | URL to verify (project page: https://research.nvidia.com/labs/srl/projects/astranomy) | unknown | LLM plus simulator | 1, 5 |
| Dex-S0 (arXiv 2611.38281) | LLM steers a learned hand controller: 3% to 63% on precision tasks | URL to verify | unknown | GPU likely | 6, 11, 18 |
| Controlled agentic study (arXiv 2611.09030) | 631 configurations varying model, skills, feedback and curriculum | URL to verify | unknown | LLM plus simulator | 1, 6, 11 |

## Which baseline for which question

- Questions 1, 2, 5: Code as Policies, Astranomy, AMP1 (LLM side); OpenVLA-OFT or π0.5 on LIBERO (trained side).
- Questions 10, 11: π0 / π0.5, SmolVLA, Octo or GR00T as the tool the LLM calls.
- Question 12: LeRobot ACT / Diffusion Policy / VQ-BeT trained on the same demos; Eureka and Pixel Code Policy as LLM-side methods.
- Questions 13, 14: the small LeRobot checkpoints (40M to 263M) as the policy to fix or shrink.
- Question 15: Demonstration-Free Robotic Control and Eureka.
- Questions 16, 18: SmolVLA, Octo small and RDT-170M as fast small controllers under a slow LLM.
