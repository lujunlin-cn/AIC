# AIC GRPO 与时序 RL 实验归档

## Qwen3.5-4B · R15

- [RTX PRO 6000 运行说明](../rtx6000/README.md)记录原实验环境、SFT LoRA 初始化、训练池、冒烟测试与共卡启动命令。
- [vLLM rollout](../rtx6000/r15_rollout_vllm.py)生成候选、计算奖励与组内优势，[CUDA trainer](../rtx6000/r15_train_cuda.py)更新 LoRA。[奖励实现](../rtx6000/r15_grpo_reward.py)和[奖励版本史](r15_reward_function_versions.md)覆盖排序代理、时间 Wasserstein、反事实基线和 oracle 轨迹。
- Run 7 复赛记录为 **35.04**，对应 SFT 父模型为 **35.44**，下降 **0.40** 分。版本史同时保留了其他轮次的训练诊断。[后续审计](05_temporal_decision_and_qwen4b.md)修正了早期对数据占位标签和指标上限的解释。
- 复现需要原 SFT adapter、训练池及其引用的媒体。训练入口采用仓库中的 RTX PRO 6000 迁移版。

## Video-ORA-9B · 组相对时序 RL

- 先用[时序训练入口](../videoora_rl/temporal_rl_smoke.py)在同一视频上下文采样多个回答，以组内 RLOO 优势、裁剪策略目标及 KL/CE 锚点训练临时时间 LoRA。[训练协议](../videoora_rl_training_protocol_20261021.md)也记录了空间 RL 的计划。
- [训练与验收](../reports/videoora_rl_training_20261021/summary.md)记录了 96 次更新。13 行、3 个源的 dev 上，模型与冻结基线的平均奖励均为 **0.3736329826**，greedy 输出逐条相同。[四步冒烟记录](../reports/videoora_rl_smoke_20261021/summary.md)记录了真实视频训练与 adapter 回读。
- T1 用候选偏好 warm-start 150 步，T2 用有限动作 RLOO 训练 300 步。留出复评后结束该路线。[候选训练代码](../videoora_rl/candidate_rl_train.py) · [原配置与留出评估统计](../reports/videoora_rl_training_20261021/recovered) · [后续审计](11_videoora_temporal_posttraining.md)
- 原实验配置里的绝对路径来自历史训练环境。重跑时，`--model` 指向另行准备的 compact BF16 checkpoint，`--package-root` 指向本归档的 [`videoora_rl/runtime`](../videoora_rl/runtime)，`--manifest` 和 `--context-dir` 指向有权使用的时序标注和视频上下文。候选实验另需 T0 的候选缓存和 T1 adapter。[候选路线说明](../videoora_rl/README_NEXT_ROUTES.md)

Video-ORA 的 JSON 记录保留原训练配置、逐步数值指标、留出评估汇总与阈值扫描。逐样本原文、视频标识、媒体、数据集和 checkpoint 由原实验资产单独保存。
