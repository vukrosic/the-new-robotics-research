#!/usr/bin/env bash
# LIBERO: 130 tasks in 4 suites (Spatial, Object, Goal, LIBERO-100), robosuite / MuJoCo.
# CPU can run it (offscreen rendering is slower without a GPU). Demos are optional.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 10
# No tags. Pinned to master on 2025-03-15.
REF="${REF:-8f1084e3132a39270c3a13ebe37270a43ece2a01}"
clone_pinned Lifelong-Robot-Learning/LIBERO "$REF" LIBERO

cat <<STEPS

Next steps:
  1. python -m venv .venv-libero && source .venv-libero/bin/activate   (Python 3.8 per upstream)
  2. cd $DEST_ROOT/LIBERO && pip install -r requirements.txt && pip install -e .
     (upstream pins torch 1.11 + CUDA 11.3; on CPU install a CPU torch instead)
  3. Demonstrations are only needed for trained baselines (question 12), not for LLM harnesses:
     python benchmark_scripts/download_libero_datasets.py --datasets libero_spatial --use-huggingface
     Ask yourself first: the four suites together are several GB.
  4. python benchmarks/libero/run.py --task 0          (dry run; add --go to run)
STEPS
