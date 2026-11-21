# Video-ORA RL 训练协议（等待 426 基线验收后执行）

## 目标和边界

目标是提高公开/授权 source-held-out 上的最终任务奖励，并保持 Video-ORA
的合法 JSON、时间解析、最大目标比例窗口和参数合同。426 个复赛视频只做一次
基线推理、格式检查和最终候选复评；不进入训练、rollout cache、reward、伪标签
或调参记录。训练部署最终仍统计基座、两份几何适配器、buffer 和所有辅助组件，
总参数必须小于等于 9B。

当前 42.48 包的确定性输出是唯一行为锚点。RL 只训练临时 LoRA，选出一个 winner
后再融合；没有通过 source-held-out 门槛的 checkpoint 不进入推理目录。

## 执行顺序

### S0：基线和数据合同

在 426 推理包通过完整性、覆盖率和几何 validator 后，固定：

- compact base、portrait/vertical LoRA 的 revision、SHA256 和参数清单；
- prompt、30 秒窗口、5 秒重叠、64 帧、640 输入、真实 PTS、2 fps anchor、
  后处理、随机种子和库版本；
- 每个公开数据集的 source、许可、帧/时间轴映射、观察 mask 和 split hash；
- 一个只按原视频 source 分组的 train/dev/holdout 划分。不能按图片或窗口随机拆分。

先对 8--16 个训练 source 做 reward 审计：人工/记录标签能否映射到原始帧，
未观察帧是否保持 unknown，baseline 候选是否能通过同一个 parser 和几何函数。
LIVE-YT 的原始视频哈希已经通过；GNMC thumbnail 的字节校验仍需单独解决，
在此之前不启动 vertical 空间 RL。

### S1：空间 RL（portrait 和 vertical 分开）

空间 RL 以包内已训练几何适配器为初始化，base、视觉塔和时间路径冻结。
每张有真实 crop GT 的图片组成一个 group：K=8 个 sampled center，加 greedy、
GT/行为 anchor 和少量合法边界扰动。所有候选都走最终 `[x,y,w]` 几何函数；
非法 JSON、NaN、越界、错误目标比例和无法构造最大窗口的候选留在 group 内并受
惩罚，不能静默丢弃。

首轮奖励只用可审计量：

```text
R = IoU(predicted_crop, ground_truth_crop)
    - 0.10 * invalid
    - 0.02 * boundary_violation
```

有真实连续框时才加入速度/加速度约束。不要把显著性、审美或模型自己预测的
subject box 当成 GT。更新采用 group-relative clipped policy gradient（RLOO/GRPO
形式），保留原适配器的 reference-KL 和行为 CE anchor；小 group 全部同分时跳过
policy gradient，但记录这一组的 reward、KL 和合法率。

空间训练各做 150--300 update，LoRA LR `1e-5`、AdamW weight decay `0.01`、
gradient clip `0.5`、K=8、group batch=4。每 50 step 写可恢复 checkpoint。

### S2：时间 RL（空间通过后再做）

时间 RL 单独训练 temporal LoRA，第一轮固定空间适配器和所有 crop 后处理。
动作来自原生事件的左/右边界移动、收缩、扩展和允许的空事件；每组强制保留
baseline greedy action。PHD2/GIF 的未选帧是 unknown，不能自动写成硬负；YTH
只使用公开 vote/ranking；manual 只有时间轴和标签完整的行才产生 binary/soft-F。

首轮先做 20--40 个 update 的行为 warm-start，使结构化回答可解析，再进入
300--500 update 的 RL。时间奖励按数据合同选择：

```text
observed-positive: 0.75 * positive_coverage
                   - 0.20 * predicted_length_ratio
                   - 0.05 * contract_penalty
complete binary:   frame-level soft-F1
vote/ranking:      weighted pairwise margin
```

KL 系数 `0.05`、行为 CE `0.25`、LoRA LR `5e-6`、K=8、clip range `[0.8,1.2]`。
奖励计算在 FP32 中完成；BF16 只用于模型 forward。每个候选保存 old log-prob、
reference log-prob、解析结果和 reward，cache 带 policy SHA，禁止跨版本复用。

### S3：选择、融合和组合复评

只按预先锁定的 source holdout 选择一个 temporal winner。用 PEFT
`merge_and_unload()` 融合到 base，删除临时 adapter 的部署引用，重新生成 8
分片 SHA、参数清单和新 `MODEL_FREEZE`。保留 portrait/vertical 两个互斥几何
适配器；时间和主体阶段 `disable_adapter()`，构图阶段按路线激活对应适配器。

融合后必须重新跑公开 holdout 的时间、空间和完整输出合同。若空间 holdout
相对原基线下降超过 `0.002`，兼容性恢复失败则回退原始 base+geometry；不能把
下降解释成随机性。

## 训练加速

1. **模型和视觉输入复用**：模型只加载一次；视觉塔 `eval()` 且冻结。提前解码
   帧、调整到 32-grid、缓存 processor CPU tensors 和 tokenized prompt；同一 group
   的 K 个候选一次性 batch generate/teacher-forced score。
2. **rollout cache**：按 `source_id/window_id/policy_sha/prompt_sha` 保存候选文本、
   token ids、old/ref log-prob、解析结果和 reward。修改 KL 或分析指标时直接重用
   cache，不重复视频解码；修改 policy 权重必须换 cache 版本。
3. **BF16/SDPA/非重入 checkpoint**：训练 forward 使用 BF16 autocast、PyTorch SDPA、
   gradient checkpointing；log-prob、reward、统计和 advantage 用 FP32。不要第一版
   引入未经验证的自定义 kernel。
4. **vLLM 作为可选 rollout worker**：先用 batched HF generate 建立正确性基线。
   若 benchmark 显示 rollout 占总时间超过 60%，再用独立 vLLM worker 做固定 policy
   版本的 K 候选采样，训练 worker 只负责 log-prob/update；每次 LoRA 更新后重新
   导出并同步 adapter SHA，不能用旧 policy 的文本配新 policy 的 old log-prob。
   vLLM 与训练进程共卡时把显存上限写入 manifest，并以 OOM/吞吐实测决定是否启用。
5. **数据流水线**：PyAV 解码 worker、pinned memory、prefetch=2--4；监控 GPU
   utilization、CPU wait 和每 group decode 时间。GPU 利用率低于 70% 且 I/O wait
   占比高时先修缓存与 batch，不能盲目增加 K。
6. **运行保护**：每个实验用 `timeout 42600`（11h50m）、每 50 step checkpoint、
   `last` 可恢复；训练、评估、融合分开进程，避免在训练中加载 426 测试媒体。

## 必须记录的质量信号

每个 update 写一行 JSONL；已有 `temporal_rl_smoke.py` 的字段作为最低 schema，
正式训练还要补上 `source_split`、`policy_sha`、`rollout_cache_sha` 和 `holdout_id`。

### Reward 和优势

- `reward_mean/std/min/max/p10/p50/p90`、`reward_delta_vs_greedy`、`reward_delta_prev`；
- `advantage_mean/std`、同分 group 比例、source macro reward；
- train/dev/holdout 分开统计，报告 paired source bootstrap 95% CI；
- reward 持续上升但 holdout 不升时，判定过拟合或 reward hacking。

### 梯度和参数更新

- 全局 `grad_norm`、未裁剪/裁剪后 norm、`grad_abs_mean`、`grad_max`、非零率、
  每层 norm 和 `grad_norm / EMA(grad_norm)`；
- `param_delta_l2 / param_l2`、每层 update ratio、梯度裁剪比例、NaN/Inf 计数；
- 重点看大小和变化：连续 3 次 `grad_norm/EMA` 超过 10 或低于 0.1、update ratio
  超过 `1e-3`、裁剪比例超过 0.5 时暂停并恢复上一个 checkpoint。梯度非零本身不算成功。

### 策略漂移和输出同一化

- response/reference KL、entropy、token 数和 EOS 位置；
- parser valid rate、contract fallback、空事件比例、整窗比例、平均/分位事件长度；
- 原文、模板（数字归一化后）、解析区间/中心的 unique rate 和 mode fraction；
- start/end 或 crop center 的均值、标准差、分位数和 source 间方差；
- 连续 64 个候选窗口中 `mode_fraction`、`unique_rate`、长度分布与 baseline 的差异。

停止/回滚信号：valid rate `<0.98`；KL 连续 3 update `>0.10`；exact/template mode
fraction `>0.75` 且 unique rate `<0.25`；空/整窗比例较 baseline 上升超过 15 个百分点；
或 holdout reward 连续 3 次下降。输出趋于同一模板时先降 LR、增 KL/CE、降低 rollout
temperature 或恢复 checkpoint，不能靠继续跑步数解决。

## 晋级门

候选只有同时满足以下条件才可融合：

- source-held-out 任务 reward 或 official-like soft-F 相对 baseline `>= +0.005`，
  paired source bootstrap 95% CI 下界 `>0`；
- valid/geometry/output contract 100% 通过，parse fallback 不上升；
- 空/整窗、平均长度、template/interval mode fraction 没有异常漂移；
- train/holdout gap 不超过 `0.02`，至少两个随机种子方向一致；
- 关闭空间适配器仍能复现时间增益，融合后空间 IoU 不低于 `-0.002`。

未过门槛的结果完整保留为负实验，写入 `EXPERIMENTS.md`，不制作提交包。

## 实验目录和回退

每次实验目录至少包含：`config.json`、`command.txt`、`env.txt`、`split_manifest.json`、
`reward_version.txt`、`rollout_manifest.jsonl`、`metrics.jsonl`、`best/`、`last/`、
`parameter_manifest.json`、`summary.md`。`best` 只按 holdout gate 选择；训练 reward
最高的 checkpoint 不自动称为 winner。所有候选都能从同一 baseline 重新加载并做
确定性复评，便于发现梯度变大、奖励上升但输出模板坍缩的假提升。
