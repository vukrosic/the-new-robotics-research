#!/usr/bin/env bash
# RoboDojo: 42 Isaac Sim tasks + 18 real tasks. Eval-only; policies connect over WebSocket.
# Needs Linux (Ubuntu 22.04), NVIDIA GPU with 16 GB+, 32 GB+ RAM, driver 570/580, ~300 GB disk.
set -euo pipefail
source "$(dirname "$0")/../_lib.sh"

check_gpu 16 yes
check_disk 300
# Pinned to main on 2026-12-01 (tag v1.1 also exists). Change REF to move.
REF="${REF:-87c83151bcd040c9d22dfeb81873321b60e4f477}"
clone_pinned RoboDojo-Benchmark/RoboDojo "$REF" RoboDojo

cat <<STEPS

Next steps (run them yourself; some need sudo, this script never uses it):
  1. Vulkan:   sudo apt install libvulkan1 mesa-vulkan-drivers vulkan-tools && vulkaninfo | head
  2. Install:  cd $DEST_ROOT/RoboDojo && bash scripts/install.sh -i && conda activate RoboDojo
               (installs Isaac Sim 5.1, Isaac Lab 2.3, cuRobo; resume with --from STEP_NAME)
  3. Assets:   sudo apt install git-lfs && git lfs install && bash scripts/init_assets.sh
               python utils/update_embodiment_config_path.py   (asset size not stated; can be large)
  4. Training data is NOT needed for LLM harnesses. It is 64 GB to 4.5 TB. Skip it.
  5. Start a policy server (see run.py), then:
               bash scripts/robodojo.sh client --task stack_bowls --policy-name <NAME> \\
                 --policy-host 127.0.0.1 --policy-port 9999 --ckpt <CKPT> --eval-num 1
Docs: https://robodojo-benchmark.com/doc/usage/install-and-download/
Policy server format: https://github.com/XPolicyLab/XPolicyLab (Standard Data Formats)
STEPS
