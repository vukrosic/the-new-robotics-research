#!/usr/bin/env bash
# Question 12 baseline: behaviour cloning vs LLM-written code on Push. CPU only, about 5 s.
set -euo pipefail
cd "$(dirname "$0")/../../.."
python3 tracks/12-llm-vs-standard-training/baseline/sweep.py
