#!/usr/bin/env bash
# Kinetix: 2D physics tasks in JAX (Jax2D), hand-made levels in sizes s/m/l plus procedural ones.
# Runs on a CPU; a GPU only speeds up RL training. Closest in spirit to this repo's envs/.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 2
REF="${REF:-v3.0.2}"   # latest release, 2026-09-24
clone_pinned FLAIROx/Kinetix "$REF" Kinetix

cat <<STEPS

Next steps (upstream tested Python 3.10):
  1. python -m venv .venv-kinetix && source .venv-kinetix/bin/activate
  2. pip install kinetix-env      (or cd $DEST_ROOT/Kinetix && pip install -e ".[dev]")
  3. python benchmarks/kinetix/run.py --task s/h4_thrust_aim.json   (dry run; add --go)
STEPS
