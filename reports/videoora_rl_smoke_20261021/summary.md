# Video-ORA temporal RL smoke（2026-10-21）

## 目的

验证 PRO6000 上的 compact Video-ORA-9B 能否对已授权 manual context 做真实视频 rollout、observed-positive reward、LoRA 反向更新和 checkpoint reload。该实验没有使用官方测试数据、官方回分或伪标签，也不代表官方成绩。

## 环境与资产

- 主机：PRO6000，NVIDIA RTX PRO 6000 Blackwell Server Edition，约 98 GiB。
- 基座：`OraRL/Video-ORA-9B@fc14c214ed1161ad05a7911740b0f6be89d1b6b9`，compact 输出头。
- 依赖：torch 2.8.0+cu128、Transformers 5.5.4、PEFT 0.20.0、Accelerate 1.12.0、PyAV 17.1.0。
- 数据：克隆目录 `data/manual/train.jsonl` 与 `data/manual/context/`，4 个 source/request，明确 `gt_frame_ids`；未选帧没有被当作负例。
- 输入修复：context JPEG 原尺寸不是 Qwen video patch 的 32-grid，运行时按比例 resize 到 32 的倍数后再送入 processor。

## 配方

- temporal LoRA：8 个 full-attention 层的 `q_proj/o_proj`，rank 4，655,360 个临时训练参数。
- 每个 update：4 个 sampled response，temperature 0.7、top-p 0.9、最多 48 token。
- reward：observed-positive coverage `0.75`、预测长度惩罚 `0.20`、非法区间惩罚；不使用未观察区间硬负。
- 4 update steps，BF16、gradient checkpointing、梯度裁剪 0.5、LoRA learning rate 5e-6。

## 结果

目标机产物：`/root/autodl-tmp/videoora42_clone/experiments/TEMPORAL_RL_PUBLIC_CONTEXT_SMOKE_20261021/`。

| step | mean reward | valid rate | grad norm |
|---:|---:|---:|---:|
| 1 | 0.5058333 | 1.0 | 0.1220 |
| 2 | 0.3000000 | 1.0 | 0.0976 |
| 3 | 0.1191667 | 1.0 | 0.1205 |
| 4 | 0.1845833 | 1.0 | 0.1308 |

4/4 steps产生合法输出且梯度非零。adapter 文件为 2,626,144 bytes，SHA256 为 `a8d174fe97fd9873793597dc4ffbc812db30b920ebfd1c066d66defaedd6e143`；重新加载 compact base + adapter 成功，训练 adapter 参数为 655,360。

## 结论与边界

S0 运行链路通过，可以进入正式 temporal RL 候选训练。这个 smoke 只证明工程和梯度合同，不证明跨 source 泛化或官方 Score 增益；正式训练必须扩大 source-level split、增加 reference-KL/行为锚点、保存完整 reward/cache manifest，并通过 paired source bootstrap 门槛后才能融合 LoRA。
