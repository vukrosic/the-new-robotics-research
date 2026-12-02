#!/usr/bin/env bash
# Meta-World: 50 MuJoCo manipulation tasks (MT1/MT10/MT50, ML1/ML10/ML45). Runs on a CPU.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 2
REF="${REF:-v3.1.2}"   # latest release, 2026-11-30
clone_pinned Farama-Foundation/Metaworld "$REF" Metaworld

cat <<STEPS

Next steps:
  1. python -m venv .venv-mw && source .venv-mw/bin/activate
  2. pip install metaworld        (or pip install -e $DEST_ROOT/Metaworld for the pinned tag)
  3. python benchmarks/metaworld/run.py --task reach-v3    (dry run; add --go to run)
STEPS
