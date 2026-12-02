#!/usr/bin/env bash
# Replays recorded LLM transcripts: no API key, no network, under 1 minute.
# scripted + llm_writes_code: 20 episodes per env. llm_every_step: 2 episodes per env.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m harnesses.run --env all --harness all --backend replay \
  --episodes 20 --every-step-episodes 2 --no-log
