# Video-ORA 下一轮 RL 提分计划（决策级 temporal policy）

## 核心改变

下一轮不再让 LoRA 直接自由生成任意时间字符串作为最终动作。先用冻结 Video-ORA 基线得到事件 `[start,end]`，为每个事件构造有限、合法、可解释的候选动作：

```text
baseline
left/right boundary shift: {-4,-2,-1,+1,+2,+4}s
joint shrink/expand: {-4,-2,+2,+4}s
empty event（仅在允许空事件的窗口）
```

所有候选先经过同一个 parser、PTS 映射和边界裁剪，再计算 reward。训练 policy 学习候选之间的偏好；部署时枚举同一候选集，用 RL policy 的 normalized log-prob 加行为锚定项做 deterministic rerank。这样即使 greedy 自由文本不变，策略概率也能直接改变最终区间选择。

## T0：候选空间和数据上限审计

使用远端已有公开资产：`public_context/train.jsonl`（406 rows、114 source groups）和 `dev_full.jsonl`（92 rows、41 source groups）。按 source 做 5-fold split，固定 hash；manual、PHD2、TVSum 分开记录。

- manual 完整标签：可使用 binary/soft-F；
- PHD2：只使用 recorded positive selection 和 observation mask，未选帧保持 unknown；
- TVSum：只作为弱 ranking/weight 信号，不写成 AIC 硬负；
- 426 复赛数据、42.49 分和任何官方回分信息永不进入候选 reward。

先在 dev_full 上计算：baseline reward、候选 oracle reward、候选 action recall 和每个 source 的可提升上限。如果 oracle 相对 baseline `< +0.005`，说明动作空间没有任务余量，停止 RL 并改候选定义；如果有余量，才进入训练。

## T1：行为 warm-start（候选偏好）

对每个训练 source，使用 reward 排序最高的合法候选和 baseline 候选构造 pairwise preference。只训练 temporal LoRA，视觉塔、空间适配器和主体/裁剪后处理冻结。

- target modules：当前 8 个完整 attention 层的 `q_proj/o_proj`；先保留 rank4，只有 action flip rate 太低才升 rank8；
- loss：chosen/rejected log-prob margin + reference KL + 原生回答 CE；
- 100--200 updates，LR `5e-6`，KL `0.02`，gradient clip `0.5`；
- 每个 source 至少保留一个 baseline anchor，防止所有候选向长区间漂移。

T1 的目标是让确定性候选 rerank 在 train source 上产生可解释 action flip，而不是追求 token loss。

## T2：候选组相对 RL

在 T1 checkpoint 上做 group-relative RLOO/GRPO，每组包含 baseline、边界扰动、joint shrink/expand 和一个 sampled candidate。优势按 source 内候选 reward 标准化；同分组跳过 policy gradient。

reward 分层实现：

```text
manual: 0.70 * soft-F + 0.20 * IoU/coverage - 0.10 * length/contract penalty
PHD2:   0.75 * observed-positive coverage - 0.20 * length - 0.05 * contract
TVSum:  pairwise vote margin，不能生成硬负
```

训练最多 300 updates，K=8，group batch=4；每 25 steps 保存 checkpoint。每次 update 记录 source macro reward、candidate action、policy rerank margin、action flip rate、valid rate、KL、梯度尺度和输出长度。

## T3：留出选择和组合复评

只按锁定的 41-source `dev_full` 选择 winner。晋级必须同时满足：

- source-macro dev reward/soft-F 相对冻结 baseline `>= +0.005`；
- paired source bootstrap 95% CI 下界 `>0`；
- 至少 2 个 source fold 方向一致；
- candidate action flip rate 有效且不是全体扩展/全体收缩；
- valid rate 100%，空事件、平均长度、p95 长度和输出 mode/unique 无异常；
- deterministic rerank 的实际区间集合发生变化，并且变化带来 dev 增益。

只有 T3 通过才 merge temporal LoRA。merge 后重新加载 base+portrait+vertical，复跑公开 dev；空间/格式回归超过 `0.002` 就回退。

## 加速和监控

- 预先缓存每个 source 的帧、PTS、processor tensors、baseline 事件和候选文本；训练只重新算候选 response log-prob，不重复自由视频 rollout；
- 同一 group 的 8 个候选一次 batch score，BF16 forward、FP32 reward/log-prob，非重入 checkpoint；
- 候选动作确定后不需要 vLLM 生成整段自由文本；若仍需 sampled candidate，使用 batched HF generate，先不引入 vLLM 同步开销；
- 每 25 steps 保存 `best_by_dev`、`last` 和 rollout cache manifest；单次训练 `timeout 42600`。

重点监控：

```text
reward mean/std/p10/p90、source macro、reward vs baseline
gradient norm/EMA、param update ratio、KL、clip fraction
action flip rate、candidate margin、predicted length、empty/full ratio
raw/interval unique rate 和 mode fraction（固定 answer 模板不计为坍缩）
```

停止条件：dev 代理连续两次窗口下降且最后窗口低于首窗口 `0.05`；KL `>0.10`；valid `<0.98`；更新比 `>1e-3`；真实 raw/interval mode `>0.75` 且 unique `<0.25`。只有“工程健康”同时满足“留出任务增益”才能保留。

## 预计执行批次

```text
T0 oracle/action-headroom        CPU + 1 GPU，< 1h
T1 pairwise warm-start           1 GPU，约 2--4h
T2 candidate RLOO                1 GPU，约 4--8h
T3 dev rerank + merge audit      1 GPU，< 2h
```

这条路线优先解决上一轮的根因：让训练 reward、policy update 和最终确定性决策使用同一个候选动作合同。没有通过 T0/T3 门槛时，不继续扫 rank、temperature 或 KL。
