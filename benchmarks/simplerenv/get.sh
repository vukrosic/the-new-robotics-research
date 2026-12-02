#!/usr/bin/env bash
# SimplerEnv: real-to-sim evaluation of real-robot policies (Google Robot, WidowX/Bridge tasks).
# SAPIEN needs an NVIDIA GPU (RTX best; ray-traced scenes are slow on others).
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 8 yes        # upstream says "NVIDIA GPU", no VRAM number; 8 GB is a guess
check_disk 20
REF="${REF:-eddb5690749a1e34267807c0f7b5eede323918d7}"   # main on 2026-09-30, no tags
clone_pinned simpler-env/SimplerEnv "$REF" SimplerEnv --submodules

cat <<STEPS

Next steps (minimal install, no RT-1 or Octo inference):
  1. python -m venv .venv-simpler && source .venv-simpler/bin/activate
  2. pip install numpy==1.24.4
  3. cd $DEST_ROOT/SimplerEnv/ManiSkill2_real2sim && pip install -e .
  4. cd $DEST_ROOT/SimplerEnv && pip install -e .
  5. python benchmarks/simplerenv/run.py --task google_robot_pick_coke_can   (dry run)
STEPS
