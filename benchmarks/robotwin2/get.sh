#!/usr/bin/env bash
# RoboTwin 2.0: 50 dual-arm tasks on SAPIEN, with domain randomization.
# Needs Linux and an NVIDIA GPU (Vulkan rendering). Shares its eval stack (XPolicyLab) with RoboDojo.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 8 yes        # 8 GB is a guess, not an upstream number. TODO: check the install doc.
check_disk 50
REF="${REF:-11702113eb0ef07d57222e2de88770d020b925c5}"   # main on 2026-12-01 ("release" tag also exists)
clone_pinned RoboTwin-Platform/RoboTwin "$REF" RoboTwin --submodules

cat <<STEPS

Next steps (upstream says install takes about 20 minutes):
  1. Follow https://robotwin-platform.github.io/doc/usage/robotwin-install.html
  2. Assets (embodiments, objects) download through the repo's scripts; check sizes first.
  3. Pre-collected trajectories (100,000+) are NOT needed for LLM harnesses:
     bash scripts/download_xpolicylab_data.sh <task names>   (only for trained baselines)
  4. Tasks: https://robotwin-platform.github.io/doc/tasks/index.html
STEPS
