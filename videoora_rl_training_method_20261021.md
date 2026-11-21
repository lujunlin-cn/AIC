# Video-ORA-9B 后续 RL 提分训练方法（2026-10-21）

## 结论

后续不对 9B 主干做全参数 PPO，也不把训练中的多个 LoRA 当成最终部署组件。可执行路线是：

1. 用 42.48 包的确定性输出建立不可变行为基线。
2. 先对 portrait 和 vertical 几何 adapter 做奖励对齐的空间 RL，原地替换各自 adapter 权重。
3. 只有空间 RL 通过源级留出门槛后，才训练 temporal LoRA 候选。
4. 按 source-held-out 结果只选一个 temporal LoRA，`merge_and_unload()` 融合进 base；最终不保留 temporal adapter，再重新复评几何 LoRA。
5. 最后让 portrait adapter、vertical adapter 按几何阶段互斥激活，重新跑完整授权输入并做参数和格式验收。

主算法是带参考策略 KL 的 group-relative policy gradient（RLOO/GRPO 形式）。每个样本一次生成 K 个候选，奖励直接计算最终合法 crop 或时间区间的任务指标；不训练 value model，不引入额外奖励模型。小数据和确定性 JSON 输出下，这比 PPO+value model 更省显存、参数和变量。

## 运行时加速原则

PRO6000 的 98 GiB 显存足够容纳 BF16 compact base、LoRA 和 rollout 激活，但吞吐瓶颈会是视频/图像处理与重复前向。因此首版实现固定以下加速策略：

- 模型只加载一次，视觉塔冻结并保持 `eval()`；训练参数只有 LoRA；使用 BF16 autocast、PyTorch SDPA 和非重入 gradient checkpointing，不额外安装未经验证的 FlashAttention kernel。
- 一个 group 的 K 个候选在 token 评分时合并成 batch；视觉输入的 processor 结果只构造一次并复用，不能对每个候选重复图像/视频编码。
- rollout 生成阶段使用 `use_cache=True`、短 `max_new_tokens` 和固定采样；更新阶段只对 response/EOS token 做 teacher-forced forward，缓存 `logp_old`、reference logp、解析结果和 reward 到磁盘。
- reference policy 不复制第二个 9B 模型；在 rollout 时用冻结 reference adapter 做一次前向并保存 token log-prob，训练 update 只重新前向 trainable adapter。
- 先单卡跑通；同一实验的 K、group batch、梯度累积和峰值显存写入 manifest。只有 GPU 利用率稳定且无 I/O 等待才提高 batch；不把多卡通信当默认加速。
- 每 50 steps 保存恢复点；rollout cache 可从中断处续跑，训练和评估分离，避免每次改 KL 或 reward 都重新解码视频。

首个真实训练 smoke 只跑 8--16 个 source、20--30 个 update，验证显存、梯度、LoRA 权重变化和 checkpoint reload；smoke 通过后才进入正式 `<12h` 任务。

## 0. 先锁定基线

固定以下内容，RL 期间不改：

- `OraRL/Video-ORA-9B@fc14c214ed1161ad05a7911740b0f6be89d1b6b9`；
- compact 输出头、完整输入词表和 8 个原始 safetensors 分片；
- 30 秒窗口、5 秒重叠、64 帧、640 边长、真实 PTS；
- 时间 prompt、构图 prompt、greedy 解码、`max_new_tokens`；
- 2 fps FrameBank、锚点预算、镜头切分阈值、双向平滑、主体保持投影和最大合法 crop；
- 随机种子、Transformers/PEFT/torch 版本和 BF16；
- 原 portrait/vertical adapter 的 safetensors SHA256。

基线必须保存一次公开/授权视频的原始输出、解析原文、事件、锚点、最终逐帧 `[x,y,w]`、参数清单和环境信息。任何 RL 候选都用同一输入、同一后处理和同一确定性解码复评。

## 1. 参数预算设计与 LoRA 融合

复现包当前总推理参数为：

```text
base + buffers + portrait + vertical = 8,999,771,458
```

因此训练阶段可以有多个临时 LoRA 候选，部署阶段只保留选中的融合结果：

- 空间 RL：加载原 adapter 的副本训练，导出时覆盖原 portrait 或 vertical adapter 的槽位；部署参数数不增加。
- 时间 RL：可以使用普通 rank 和更多层的 LoRA。每个候选都从同一个冻结 compact base 开始，训练结束后只选择一个 source-held-out 最好的候选。
- 选中的 temporal LoRA 用 PEFT `merge_and_unload()` 融合进 compact base，并导出新的 base 权重；融合后参数数量仍是 base 原有参数数量。临时 temporal adapter、其他候选和 reference adapter 不进入最终目录。
- 融合后的 base 会改变原始 hash，因此必须生成新的 `MODEL_FREEZE_TEMPORAL_MERGED.json`、8 分片 SHA256、配置和参数清单；不能继续假装它是原始 `MODEL_FREEZE.json`。
- 原 portrait/vertical LoRA 是互斥的几何专家，不能把两份都 merge 到同一个 base 中。合并 temporal 后保留两份几何 adapter；如果融合导致构图回归，再以融合后的 base 为起点重训/微调几何 adapter。
- 最终必须实际统计融合 base、两个几何 adapter、buffer 和所有辅助组件。融合本身不增加参数，但不能把融合前后两个 base 同时放进推理目录或提交包。
- 不添加 value head、奖励模型、检测器、OCR 或第二个大模型；不使用 QLoRA 作为绕过参数上限的理由。

融合的验收顺序固定为：

```text
base + original geometry adapters
        -> train temporal LoRA candidates
        -> source-held-out select exactly one
        -> merge selected temporal LoRA into base
        -> reload merged base + portrait + vertical
        -> re-evaluate spatial and temporal contracts
```

若融合后的 base 使 A/B 空间 holdout 相对原基线下降超过 `0.002`，先做一次几何 adapter compatibility retrain，再决定是否保留 temporal merge；不能直接把下降归因于随机性。

融合操作本身只允许在 winner 选定后执行，伪代码如下：

```python
policy.set_adapter("temporal_rl")
merged = policy.merge_and_unload()
assert not any("lora_" in name for name, _ in merged.named_parameters())
merged.save_pretrained(out_dir, safe_serialization=True, max_shard_size="2GB")
```

随后从 `out_dir` 重新加载模型，加载 portrait/vertical adapter，分别运行原始构图 prompt 和公开 holdout。不能在同一目录中用旧 base 文件覆盖融合结果，也不能把未被选中的 LoRA 当成 ensemble 成分。

## 2. 空间 RL：第一主线

### 2.1 训练对象和数据

portrait 与 vertical 分两个实验，不能在一个 optimizer 中混合：

- portrait：包内 LIVE-YT 公开构图标签，37 个 source、222 张帧图，目标 9:16，按 source 分组切分；
- vertical：包内 GNMC 公开人工构图标签，420 张图，目标 16:9，按 source hash 分组切分；
- 已授权的 manual/context 数据只在存在明确构图框或中心标签时用于空间奖励；只有 RGB 序列和时间标签的样本不能伪造 crop GT；
- `public_raw` 大 tar 先保留 inventory，不把其中无法审计来源或标签的内容直接混入 reward。

固定一个 source-level split，并在第一次训练前写入 `split_manifest.json`。小数据至少做 5 个 source fold 的诊断；模型选择只看预先锁定的 holdout，不能按图片随机拆分。

### 2.2 候选生成

每张图构造一个 rollout group：

- 当前 RL policy 从官方 adapter 权重初始化；
- K=8 个 sampled response，temperature=0.7、top-p=0.9、最多 32 个新 token；
- 加入一个 greedy response 和一个人工 GT response 作为 anchor；
- 只对 response token 和 EOS 求 log-prob，不对 prompt、图像 token 或 padding 求梯度；
- JSON 解析后把 `[0,1000]` 中心映射成最大合法目标比例窗口，去重相同中心；
- 非法 JSON、NaN、越界、非目标比例或无法构造最大窗口的候选保留在 group 中并给负奖励，不能静默丢弃。

### 2.3 奖励

奖励必须在最终 `[x,y,w]` 几何上计算，而不是只比较文本字符串。对标签 crop `G` 和预测 crop `P`：

```text
R_i = IoU(P_i, G)
      - 0.10 * invalid_i
      - 0.02 * boundary_violation_i
```

合法最大窗口的 width 固定为官方几何规则计算值；不把缩放或任意放大当作额外自由度。`IoU` 已经包含中心偏差，因此首轮不再叠加未经验证的显著性、主体或审美分数。

若一条视频具有连续构图标签，第二阶段才加入相邻中心变化惩罚：

```text
R_track = R_i - 0.02 * clipped_velocity - 0.01 * clipped_acceleration
```

没有真实连续框时不使用这个项，避免把平滑先验错误当作人工偏好。

### 2.4 更新公式

对同一 group 的奖励做 leave-one-out 标准化：

```text
A_i = clip((R_i - mean(R_-i)) / (std(R_-i) + 1e-4), -3, 3)
```

第一版每个 rollout 只做一次 optimizer update，避免在小 group 上重复过拟合。保存采样时的 `logp_old`，使用 PPO clip 保护步长：

```text
ratio_i = exp(logp_new_i - logp_old_i)
L_pg = -mean(min(ratio_i*A_i, clip(ratio_i, 0.8, 1.2)*A_i))
L = L_pg + 0.02 * KL(response || reference)
    + 0.15 * CE(human_response)
    - 0.001 * entropy
```

`reference` 是包内原始 adapter，空间 RL 不能离开它太远；`CE` 是行为锚点，防止采样奖励稀疏时格式崩溃。只更新 RL adapter，BF16 forward、FP32 reward/log-prob、gradient clip=0.5、AdamW、LoRA learning rate `1e-5`、weight decay `0.01`。初始实验 300 update steps，group batch 4，K=8，每 50 steps 保存可恢复 checkpoint。

如果一个 group 的所有合法候选 reward 相同，跳过 policy gradient，但仍记录 valid rate、IoU 和 KL；不能人为制造优势。

### 2.5 空间晋级门

每个 arm 都报告 source macro IoU、paired source bootstrap 95% CI、valid JSON rate、center error、最差 10% source 和平均 KL。RL 候选只有同时满足以下条件才可进入组合推理：

- 至少一个 arm 的 holdout source macro IoU 增益 `>= +0.005`，且 paired bootstrap CI 下界 `> 0`；
- 另一 arm 不出现 CI 下界 `< -0.002`；
- 合法输出率为 100%，最大窗口和边界约束无回归；
- 原始时间定位在关闭 temporal adapter 时字节级/数值级保持一致。

没有通过时保留 checkpoint 作为负结果，不制作官方候选，不继续扫描温度、KL、权重或 prompt。

## 3. 时间 RL：条件主线，最后融合一个候选

时间 RL 不能把当前 9B 的自由文本时间回答直接交给无约束 PPO。采用“原生文本 policy + 合法区间 reward”的小步 RLOO；训练时可以使用足够容量的 temporal LoRA，选出一个候选后再融合进 base。

### 3.1 数据合同

只使用公开或已授权的时间信息：

- PHD2/GIF 的 recorded user selections：只表示被观察到的正选择；未选帧是未观察，不是负例；
- YouTube Highlights 的公开 soft votes 或相对排序：作为弱权重 pairwise 约束；
- manual/context 中 `known_binary_grade` 且来源和时间轴完整的片段：才允许产生明确正/负项；
- 没有明确来源、时间轴、观察 mask 的字段只进入审计，不进入 reward。

样本按原视频 source 分组。训练/确认 split 在 rollout 前锁定并哈希；手工包中标记为 `previously_consumed_development` 的样本不得被称为独立确认集。

### 3.2 候选和动作

先用冻结基线得到窗口事件 `[s,e]`，再从 temporal policy 采样合法 `<answer> s to e </answer>`。每个 group 强制包含：

- 基线 greedy 区间；
- 左边界移动 `{-4,-2,-1,0,1,2,4}` 秒的有效候选；
- 右边界移动同集合的有效候选；
- 边界同时收缩/扩展的候选；
- 明确的空事件候选（仅在窗口允许空事件时）。

所有候选先经过 `parse_temporal` 和窗口边界裁剪。长到覆盖整个窗口、反向区间、无穷数和解析失败给 contract penalty，不能让“选全片”通过长度奖励。

### 3.3 时间奖励

对 PHD2 这种正选择集合，使用带长度约束的 observed-positive reward：

```text
coverage = selected_positive_mass_inside_prediction / total_observed_positive_mass
length_penalty = predicted_duration / window_duration
R = 0.75 * coverage - 0.20 * length_penalty - 0.05 * contract_penalty
```

对完整 binary manual 片段，改用帧级 soft-F1，并按 source 求宏平均。对 YTH soft vote，使用 vote 作为正样本权重和 pairwise margin；不把自动未选区间写成硬负。若一个样本没有任何可信正标签，只训练 KL/格式锚点，不更新 temporal reward。

首轮只改变区间边界，固定空间 adapter、2 fps anchor、平滑和 crop policy；因此时间结果能归因于时间 policy。时间 RL 的 KL 系数提高到 `0.05`，human/native CE 权重 `0.25`，LoRA learning rate `5e-6`，K=8，最多 500 update steps。可以并行训练 2--3 个不同 seed 或 target-module 配方，但它们都必须从同一 base 和同一 split 开始，最后只保留一个 winner。

### 3.4 时间晋级门

时间 RL 只有在 source-level public holdout 的 soft-F/帧级 F 增益 `>= +0.005` 且 paired bootstrap CI 下界 `>0` 时才继续。还必须检查：

- 空事件比例没有异常升高；
- 预测区间平均长度没有超过基线的 1.25 倍；
- 事件边界误差和 parse fallback 不恶化；
- 在空间 adapter 关闭时仍能复现该增益；
- 组合到完整公开视频链路后，空间 IoU 和输出合同不回归。

否则 temporal RL 立即回退到原生时间基线；不因为局部 F1 提升而制作提交包。

## 4. 融合后的推理路由

temporal LoRA 融合后，最终推理只剩 base 与两份几何 adapter，路由必须明确，不能让 adapter 状态泄漏：

```text
时间事件：base 已包含选中的 temporal merge，保持 `disable_adapter()`
主体框：disable_adapter()
portrait 构图：set_adapter("portrait")
vertical 构图：set_adapter("vertical")
native 构图：disable_adapter()
```

融合前后的时间输出必须用同一公共 holdout 比较；主体和构图调用仍只能激活 portrait/vertical 或 `disable_adapter()`。增加单元测试：每个路由前后记录 active adapter、首层 LoRA 梯度/输出差、以及同一输入的确定性响应。

## 5. 训练执行顺序

目标机 `/root/autodl-tmp/videoora42_clone/` 下按以下顺序执行：

1. 完成 8 分片下载，逐片 SHA256 与 `MODEL_FREEZE.json` 核验；删除/忽略所有 `.incomplete`，不把它们当模型。
2. 用包内 `verify_package.py`、`self_test.py` 和 `tools/rebuild_compact.py` 完成 S0；记录 `env.txt`、`nvidia-smi`、git/包 SHA。
3. 先跑一个授权视频的冻结基线，核对 PTS、事件、构图调用、逐帧整数框和参数字段。
4. 做 `SPATIAL_RL_PORTRAIT_V1`，再做 `SPATIAL_RL_VERTICAL_V1`；每次只改一个 adapter。
5. 两个空间 arm 通过门槛后，做 2--3 个 `TEMPORAL_RL_*` 候选；否则停止时间 RL。
6. 按锁定 holdout 只选一个 temporal winner，融合到一个新 base；重新检查 A/B，必要时兼容性重训。
7. 组合推理只保留一个固定候选，完成参数清单、输出 validator、ZIP 往返和失败案例。

当前克隆资产没有 LIVE-YT/GNMC 的原始构图媒体，只有包内训练清单和已传的 context/raw 视频。因此实际执行采用资产分支：S0 完成后先运行 `TEMPORAL_RL_PUBLIC_CONTEXT_V1` 的小规模真实 smoke，奖励只使用 manual 中完整时间标签和 PHD2 的 observed-positive mask；该 smoke 不把 temporal proxy 当官方分数。只有 exact crop GT 媒体和哈希清单恢复后，才运行 `SPATIAL_RL_PORTRAIT_V1`/`SPATIAL_RL_VERTICAL_V1`。这保证“下载完成即开始 RL”有合法的高质量输入，同时不制造空间伪标签。

正式训练命令必须套：

```bash
timeout --signal=TERM --kill-after=3m 11h50m \
  .venv/bin/python rl/train_<experiment>.py --config configs/<experiment>.json
```

每个实验目录至少保存 `config.json`、`command.txt`、`split_manifest.json`、`reward_version.txt`、`progress.json`、`best`、`last`、`metrics.json`、`parameter_manifest.json` 和 `summary.md`。

## 6. 绝对禁止的训练信号

- 官方测试标签、测试视频、测试索引、官方 cache 或任何由官方分数反推的逐视频信息；
- 用“未被用户选择”自动生成 PHD2 硬负例；
- 用官方回分选择 temperature、阈值、KL 或 adapter；
- 把本地 proxy IoU/F1 写成官方分数；
- 把无法审计来源的 raw tar 混合进 reward；
- 为了追求 RL 名义而训练全参数 9B、value model 或额外大 teacher；
- 在没有 source-held-out 正增益时制作官方候选。

这条路线的首个成功标准不是训练 loss 下降，而是固定公开/授权 source holdout 上的任务奖励和最终几何/时间合同同时改善。
