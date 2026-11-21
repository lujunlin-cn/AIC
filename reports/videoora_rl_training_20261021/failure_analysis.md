# TEMPORAL_RL_PUBLIC_CONTEXT_V1 失败原因分析

## 已排除的原因

训练 adapter 确实被加载并生效。PRO6000 上对同一个 dev response 做 teacher-forced log-prob 对照：

```text
active adapter logp = -4.6190133
frozen base logp    = -4.8825531
delta               = +0.2635398
active_adapters     = ['default']
```

adapter 有 `655,360` 个训练参数，最大权重绝对值约 `0.0162`。因此不是梯度断开、adapter 没加载或 checkpoint 为空。

训练过程本身也通过工程质量门：96/96 steps、valid rate 1.0、最大梯度范数约 0.948、最大参数更新比约 7.07e-4，raw/interval 输出没有坍缩。

## 主要失败机制

1. **训练动作和部署动作不一致。** 训练对自由文本 sampled response 做 RLOO/PPO 风格更新，部署评估用一次 deterministic greedy generation。adapter 改变了候选 token 的 log-prob，但没有稳定改变首个 greedy 区间；因此 dev 的 raw 输出 13/13 与 base 完全相同。
2. **reward 不是最终决策目标。** `0.75*observed_positive_coverage - 0.20*length_ratio` 对 PHD2 这类记录选择只表示“观察到的正例”，不能代表完整官方 F；它也会把不同长度、边界和未知区域压缩成一个粗标量。训练 reward 后段均值略高，但没有迁移到 dev。
3. **dev 太小且 source 覆盖不匹配。** 本次训练用 manual train 的 8 source groups，评估只用了 manual dev 的 3 source groups、13 rows。这个 dev 可做 smoke，但不足以选择一个 9B temporal policy。远端已有更合适的 `public_context/dev_full.jsonl`：92 rows、41 source groups，包含 manual、PHD2 和 TVSum；它也必须保留各自的 observation mask 和弱标签语义。
4. **没有利用动作候选的可解释结构。** baseline 区间的左/右边界移动、收缩、扩展和空事件本来是有限动作；自由生成让很小的 LoRA 改变量被 tokenizer/greedy 阈值吸收，产生“log-prob 变了、决策没变”的无效更新。

## 结论

这轮 RL 是工程资格实验，不是任务增益实验。不能 merge adapter。下一轮必须把 temporal policy 训练和推理都改为同一个有限候选动作合同，并在 41-source dev_full 上以 source-macro 指标选择；继续增加自由文本 RL 步数或只调学习率没有依据。
