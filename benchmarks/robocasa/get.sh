#!/usr/bin/env bash
# RoboCasa (RoboCasa365): 365 kitchen tasks, 2,500+ scenes, robosuite / MuJoCo.
# Can run on a CPU; kitchen assets are about 10 GB.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 20
REF="${REF:-e1e5355827e76b937255d252d053017e9a225bbd}"   # main on 2026-11-28 (after v1.0.1 horizon fix)
clone_pinned robocasa/robocasa "$REF" robocasa

cat <<STEPS

Next steps:
  1. conda or venv with Python 3.11 (see upstream README)
  2. git clone https://github.com/ARISE-Initiative/robosuite && pip install -e robosuite
  3. cd $DEST_ROOT/robocasa && pip install -e .
STEPS
if confirm "Download kitchen assets now (about 10 GB)?"; then
  (cd "$DEST_ROOT/robocasa" && python -m robocasa.scripts.download_kitchen_assets)
else
  say "Skipped. Later: python -m robocasa.scripts.download_kitchen_assets"
fi
