# AIC 2026 · 视频高光剪辑与智能重构图

本团队项目使用视频大模型从长视频中选出高光帧，并为指定画幅生成连续裁剪框。项目覆盖了奖励设计、强化学习、监督微调、留出评估和比赛部署。

**最终完整系统获得 46.00 分**，同一批 890 个视频上的基线为 44.65 分。最终方案沿用两套经过监督微调的构图 LoRA，并结合真实时间戳对齐、偏好示例和声画候选选择。完整推理系统约 8.998B 参数及缓冲，低于比赛的 9B 上限。比赛分数来自项目保存的参赛者回报。[成绩与交付记录](videoora_spatial_sft/evidence/competition_results.json)

## 三项后训练实践

| 实践 | 实现与结果 | 代码与证据 |
| --- | --- | --- |
| **Qwen3.5-4B · GRPO** | 实现 vLLM 批量 rollout、组内优势估计和 CUDA LoRA 更新，迭代排序、时间距离和反事实奖励。代表性实验回分 **35.04**，对应的 SFT 对照为 **35.44**。 | [Rollout](rtx6000/r15_rollout_vllm.py) · [训练](rtx6000/r15_train_cuda.py) · [奖励版本史](docs/r15_reward_function_versions.md) |
| **Video-ORA-9B · 时序 RL** | 在真实视频上下文中采样区间，用组内 RLOO、裁剪策略目标和参考策略约束训练 LoRA。完成 **96 次更新**和权重回读，13 条留出样本的贪心输出均与基线一致。随后完成 **300 步**有限动作 RLOO，留出评估未发现提升。 | [训练](videoora_rl/temporal_rl_smoke.py) · [有限候选 RLOO](videoora_rl/candidate_rl_train.py) · [留出评估](reports/videoora_rl_training_20261021/summary.md) |
| **Video-ORA-9B · 构图 SFT** | 冻结基座，在 LIVE-YT-VC 上分别训练原图视角与转置视角 LoRA，**各 1,400 步**。在 200 个留出视频上，两路构图的逐视频宏平均 IoU 分别从 **0.6075 提升至 0.6272**、从 **0.4606 提升至 0.5861**。两套适配器进入最终系统。 | [训练与复现](videoora_spatial_sft/README.md) · [原图视角结果](videoora_spatial_sft/evidence/arm_a_summary.json) · [转置视角结果](videoora_spatial_sft/evidence/arm_b_summary.json) |

## 深入阅读

- GRPO 奖励迭代、时序 RL 配置、逐步指标和留出评估。[实验归档](docs/grpo_archive.md)
- 项目里的时序建模、空间构图、数据与评估研究。[历史研究索引](docs/index.md)
