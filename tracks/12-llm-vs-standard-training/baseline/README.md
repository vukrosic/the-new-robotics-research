# Behaviour-cloning baseline for question 12

This is the behaviour-cloning baseline for README question 12 (can an LLM train a robot policy that beats the standard training recipe?).
`learned_policy.py` trains a 4,994-parameter numpy MLP on 1, 3, 10, 30 and 100 scripted demos of `push`; `sweep.py` scores each on 50 episodes next to the recorded Haiku-written code.
Result: behaviour cloning first matches the LLM-written code (100% success) at 100 demos.
Run it with `bash tracks/12-llm-vs-standard-training/baseline/run.sh` (about 5 s, CPU only); output goes to `results/sweep.jsonl` and `results/sweep.png`.
