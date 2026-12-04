# 机器人研究的新问题

[English](README.md) | 中文

**Fable 5.2 和 GPT-6.2 已经超过了专门训练的机器人模型。机器人研究现在该做什么？**

Fable 5.2（Anthropic）于 2026 年 11 月 9 日发布，GPT-6.2 Sol 和 GPT-6.2 Astra（OpenAI）于 2026 年 11 月 17 日发布。

这些大模型从没用机器人数据训练过，却在公开的操作基准上超过了训练好的机器人模型。RoboDojo Sim 排行榜（2026 年 12 月 2 日）上，Fable 5.2 作为 Anthropic 的非排名智能体条目得分 64.90，排名第一的 VLA（Era0）是 43.80。在 RoboLab-120 上，一个大模型智能体得分 85.6%，最好的 VLA 是 49.2%（AMP1，arXiv 2611.09892）。

这个仓库要回答：机器人研究里哪些部分被取代了，哪些变成大模型调用的工具，哪些仍然需要。每个问题都先在 CPU 上做小规模实验。

![7 个环境，每个由手写策略控制](assets/envs.png)

7 个小环境（红色圆点是机器人）。每个在 CPU 上不到一秒就能跑完，并且都有一个调难度的旋钮：方块数量、目标速度、插槽间隙、思考延迟、视野半径、记忆延迟。

## 一起写论文

我们正在写一篇社区论文：大模型应该怎样控制机器人？写代码、训练模型、实时决策，还是直接改权重。选一个点子，用 `python -m speedruns.rerun` 跑起来，在群里分享分数和动图。贡献者成为论文合著者，或写进致谢。第一版预印本：2026 年 12 月 8 日。从 [speedruns/README.md](speedruns/README.md) 开始。

| 群 | 语言 | 加入方式 |
|---|---|---|
| 微信群 WeChat | 中文 | <img src="assets/groups/wechat.png" width="140" alt="微信群二维码"><br>用微信扫码。有效期至 2026 年 12 月 11 日。 |
| 抖音群 Douyin | 中文 | <img src="assets/groups/douyin.png" width="140" alt="抖音群码"><br>用抖音扫码，或搜索群号 950479064119。抖音码有效期至 2026 年 12 月 11 日。 |
| 小红书群 RedNote | 中文 | <img src="assets/groups/rednote.png" width="140" alt="小红书群二维码"><br>用小红书扫码。有效期至 2027 年 1 月 1 日。 |
| Discord | 英文 | https://discord.gg/6AbXGpKTwN |
| X | 英文 | https://x.com/VukRosic99 |

二维码过期了？在 Discord 或 X 私信我们，获取新的。

## 研究问题

完整列表和每个问题的设置、启动命令见 [questions/](questions/README.md)。还没写成问题文件的想法在 [IDEAS.md](IDEAS.md)（I1 到 I16）。

**A. 每一步都决策，还是一次写好代码**
1. 场景里只有机器人在动时，大模型一次写好控制代码，成功率和每一步都由大模型决定一样高吗？
2. 目标一直在移动时，一次写好的代码还管用吗？还是大模型必须边跑边决策？
3. 物体数量从 1 增加到 8，到多少个时一次写好的代码失效，而逐步决策还能成功？
4. 中途发生意外（方块被撞走），一次写好的代码能恢复吗？还是只有一直盯着的大模型才行？
5. 在成功次数相同的情况下，每种方式要花多少次大模型调用、多少钱？
6. 大模型应该每一步都介入、每隔几步介入，还是只在代码报告卡住时介入？哪种每次调用带来的成功最多？

**B. 大模型的答案用什么形式**

7. 大模型能否写出一串固定动作，不看环境反馈就完成任务？在哪些任务上会失败？
8. 大模型能否不经训练、直接写出一个小机器人网络的权重数字？网络大到多少（14、100、1,000 或 10,000 个数）还能用？
9. 同一个任务上，代码、动作序列、权重，哪种形式成功率最高？

**C. 旧方法变成工具**

10. 如果大模型可以用“拿起红色方块”这样的指令调用 VLA，它能同时超过单独的大模型和单独的 VLA 吗？
11. 旧方法（VLA、抓取模型、运动规划器、强化学习技能）里，哪一个作为工具对大模型帮助最大？在哪些任务上？

**D. 大模型做机器人研究员**

12. 同样的示范数据、10 分钟 CPU，大模型训练出的机器人策略能超过标准训练方法吗？
13. 一个训练好的机器人策略有 30% 的失败率，大模型能找出原因并修好吗？
14. 大模型能把一个机器人策略压缩到十分之一大小，同时成功率不变吗？
15. 没有任何人类示范，大模型能否自己写一个仿真专家、生成训练数据、训练出能用的策略？

**E. 世界不会等你思考**

16. 大模型思考时世界继续运动，每次决策最慢能想多久（0.05、0.5、5 或 20 秒），接球、平衡杆、搬运物体还能成功？
17. 如果告诉大模型它有多慢，它能提前规划（瞄准球将要到的位置），把损失的成功率找回来吗？
18. 哪些任务无论大模型怎么规划，都必须在下面配一个快速的小控制器？

## 大模型控制机器人的四种方式

| 方式（harness） | 大模型做什么 | 每回合调用次数 |
|---|---|---|
| `llm_every_step` | 看当前状态，每隔 `decide_every` 步选下一个动作 | 很多 |
| `llm_writes_code` | 一次写好 Python 策略，之后代码独立运行，不再调用大模型 | 一次（修代码时几次） |
| `llm_calls_tools` | 规划并调用工具：移动到某点、保持速度、一个训练好的技能 | 每个子任务几次 |
| `llm_brain_small_controller` | 大模型写一个小控制器，控制器每一步都跑；卡住或定期时大模型重写它 | 每次更新计划一次 |

另外有两个基线：`scripted`（手写控制器）和问题 12 里的小型行为克隆网络。

`--think-steps N` 选项让世界在大模型思考时继续走 N 步，期间机器人保持旧动作（问题 16 到 18）。

## 快速开始

```bash
pip install -r requirements.txt
bash demo.sh
```

演示在 CPU 上不到一秒，不需要 API key。它用 `replay` 后端回放录好的 Claude Haiku 对话，在 `push` 和 `moving_target` 两个环境上比较 `scripted`、`llm_every_step`、`llm_writes_code`。

自己跑一个设置：

```bash
python -m harnesses.run --env push --harness llm_writes_code --backend replay --episodes 20
```

要用真实模型，把后端换成 `claude_cli`、`codex_cli` 或 `command`（任何从标准输入读提示词的命令行工具）。用你自己的智能体和账号。见 [tutorials/01-first-harness.md](tutorials/01-first-harness.md)。

## 公开基准和基线模型

- `benchmarks/`：RoboDojo、LIBERO、ManiSkill3、RoboTwin 2.0、SimplerEnv、Meta-World、CALVIN、RoboCasa、Kinetix。每个有一个 `get.sh`（固定版本克隆，超过 1 GB 前会询问）和一个 `run.py` 接口桩。仓库本身不包含这些代码。
- `baselines/`：`models.json` 列出 24 个 VLA、小策略和大模型控制器仓库；`get_model.py --list` 查看，`--dry-run` 只显示大小不下载。

## 目录

```
README.md / README.zh.md   说明
AREAS.md           10 个旧研究方向：判断、证据、检验方法
IDEAS.md           还没写成问题文件的想法 I1-I16
LITERATURE.md      按方向分组的论文：证明了什么，留下了什么问题
CONTRIBUTING.md    如何添加 harness、环境、研究方向或结果
envs/              7 个 2D 小环境
questions/         每个研究问题一个文件
harnesses/         控制机器人的方式和运行脚本
results/           runs.jsonl，每回合一行
tracks/            研究方向，每个一个文件夹
benchmarks/        公开基准的下载脚本
baselines/         基线模型列表和下载脚本
```

## 参与

挑一个问题或想法，开一个 issue 写上编号，然后按 [CONTRIBUTING.md](CONTRIBUTING.md) 提交。所有结果都写进 `results/runs.jsonl`，方便比较。
