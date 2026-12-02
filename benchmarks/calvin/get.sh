#!/usr/bin/env bash
# CALVIN: 34 language-conditioned tasks, chained 5 in a row; PyBullet; 4 scene splits A-D.
# Sim runs on a CPU (EGL rendering is faster with a GPU). Full datasets are very large.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 0 no
check_disk 10
REF="${REF:-fa03f01f19c65920e18cf37398a9ce859274af76}"   # main on 2025-09-08, no tags
clone_pinned mees/calvin "$REF" calvin --submodules

cat <<STEPS

Next steps:
  1. Follow the install in $DEST_ROOT/calvin/README.md (conda env, ./install.sh).
  2. Evaluation needs a dataset folder for scene configs. Use the small one:
       cd $DEST_ROOT/calvin/dataset && sh download_data.sh debug     # 1.3 GB
     The D / ABC / ABCD splits are far larger; LLM harnesses do not need them.
  3. Plug the LLM in as CustomModel (see run.py), then:
       python calvin_models/calvin_agent/evaluation/evaluate_policy.py --dataset_path <PATH> --custom_model
STEPS
