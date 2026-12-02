#!/usr/bin/env bash
# ManiSkill3: GPU-parallel SAPIEN simulator with many manipulation tasks.
# CPU sim works on Linux and Windows; GPU sim needs an NVIDIA GPU on Linux. Rendering needs Vulkan.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 10
REF="${REF:-v3.0.1}"   # latest release, 2026-04-21
clone_pinned mani-skill/ManiSkill "$REF" ManiSkill

cat <<STEPS

Next steps:
  1. python -m venv .venv-ms3 && source .venv-ms3/bin/activate
  2. pip install --upgrade mani_skill && pip install torch
     (or pip install -e $DEST_ROOT/ManiSkill to match the pinned tag)
  3. Vulkan setup: https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan
  4. Some tasks download object assets on first use; ManiSkill asks before it does.
  5. python benchmarks/maniskill3/run.py --task PickCube-v1     (dry run; add --go to run)
STEPS
