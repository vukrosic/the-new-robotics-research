# Question 12: stronger learned baselines

v0 compares the LLM-written code policy with one behaviour-cloning MLP. A crossover only counts once it holds against the current best methods below, each kept at 20M parameters or fewer.

| Method | Arm | arXiv | Why it is here | In v0 |
|---|---|---|---|---|
| Pixel Code Policy | code | 2611.40331 | Current best code-policy protocol: an agent writes non-neural programs from demos, checked by cross-demo validation | protocol followed by `llm_writes_code`; full method planned |
| Demonstration-Free Robotic Control via LLM Agents | code, zero demos | 2601.20334 | Sets the zero-demo point of the code curve | planned |
| Diffusion Policy | learned | arXiv id to add | Standard strong imitation policy | planned |
| ACT (action chunking with transformers) | learned | arXiv id to add | Standard chunked imitation policy | planned |
| VQ-BeT | learned | arXiv id to add | Handles demos with several valid ways to do the task | planned |
| Flow-matching policy (π0-style head) | learned | arXiv id to add | Action head used by current VLAs, run at small scale | planned |

Current v0 baseline: a behaviour-cloning MLP trained on 1, 3, 10, 30 and 100 demos. It is the weakest learned arm, so a v0 result that code wins is a lower bound for the learned side, not a final answer.

To add a baseline: implement it next to the v0 learned policy, train it on the same demo splits, and add its success column to the track output. See [../../CONTRIBUTING.md](../../CONTRIBUTING.md).
