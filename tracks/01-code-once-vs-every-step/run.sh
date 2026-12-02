#!/usr/bin/env bash
# Track 1: code written once vs the LLM deciding every step, on a 7-cell difficulty grid.
# Replays recorded Haiku transcripts: no API key, no network, a few seconds on a CPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 tracks/01-code-once-vs-every-step/sweep.py "$@"
