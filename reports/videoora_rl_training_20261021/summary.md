# TEMPORAL_RL_PUBLIC_CONTEXT_V1 质量验收（2026-10-21）

## 训练完成

- PRO6000 qualification 完成 `96/96` updates，91 train rows、8 source groups。
- adapter 已生成，训练进程退出码为 0；dev 评估和质量门退出码均为 0。
- 数值/工程质量：valid rate `1.0`；quality gate `continue`；最大梯度范数 `0.9484`，相对首步最大约 `3.39x`；最大参数更新比 `7.07e-4`；KL 最小约 `-0.0503`；最近 raw/interval 输出没有坍缩（quality gate 的 mode/unique 条件通过）。

## 任务质量结论

使用同一 13 行、3 source-group manual dev split，对冻结 compact base 和 RL adapter 做确定性 greedy 评估：

```text
baseline mean reward = 0.3736329826149646
RL mean reward       = 0.3736329826149646
raw outputs changed  = 0 / 13
valid rate           = 1.0 / 1.0
```

RL 训练过程中的 train reward 后段均值高于首段，但该变化没有迁移到 dev；dev raw 输出逐行完全相同。因此这个 adapter 没有可识别的留出增益，不能融合进 base，也不能制作 RL 提分提交包。它保留为可复现的负结果和监控基线。

训练与对照证据在本目录：`metrics.json`、`dev_eval.json`、`dev_eval_baseline.json`、`quality_gate.json`、`config.json`。官方测试标签、42.49 分和 426 预测没有进入 reward 或 dev 对照。
