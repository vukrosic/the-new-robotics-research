# Tracks

Each track is one research question that gives a result either way. Each runs at small scale on a CPU.

| # | Track | Question | State |
|---|---|---|---|
| 1 | [Code once vs every step](01-code-once-vs-every-step/QUESTION.md) | When does code written once stop working, so the LLM must decide every step? | v0: `bash tracks/01-code-once-vs-every-step/run.sh` |
| 2 | Thinking speed: the world doesn't wait | When the world keeps moving while the policy or LLM thinks, at what world speed does a faster, smaller controller beat a slower, smarter one? | planned |
| 3 | Which simulator error breaks a policy | A policy trained with slightly wrong physics: which single error hurts most (friction, mass, contact stiffness, action delay, sensor noise, timestep), and does the ranking change with the task or the policy type? | planned |
| 4 | The last millimeter | As insertion clearance tightens, how much failure comes from perception, the action head, and running actions in chunks? | planned |
| 5 | Memory vs delay | How does success fall as the delay between seeing a cue and using it grows, and do memory designs swap places at long delays? | planned |
| 12 | [LLM vs standard training](12-llm-vs-standard-training/baseline/README.md) | Given the same demos and CPU time, can an LLM train a robot policy that beats the standard recipe? | baseline only: `bash tracks/12-llm-vs-standard-training/baseline/run.sh` |

Open questions are in [../questions/](../questions/README.md); unnumbered ideas are in [../IDEAS.md](../IDEAS.md). To start a planned track, follow "Add a track" in [../CONTRIBUTING.md](../CONTRIBUTING.md).
