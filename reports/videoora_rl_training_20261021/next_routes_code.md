# T2 后续路线代码（2026-10-21）

已实现并同步到 PRO6000：

- `videoora_rl/candidate_contract_v2.py`：`±0.5/1/2/4s` 边界动作、joint shrink/expand、center-scale、empty，统一裁剪与动作几何报告。
- `videoora_rl/confidence_gated_rerank.py`：policy score 的 margin、top-gap、标准化 margin、最大边界距离和全局方向门控；标签只用于事后审计。
- `videoora_rl/reward_alignment.py`：manual 完整 candidate F1/IoU、PHD2 observed-positive coverage、TVSum 连续评审分 pairwise margin；未知帧不转硬负例。
- `videoora_rl/build_multiscale_cache.py`：从 T0 baseline cache 构造多尺度候选 reward cache。
- `temporal_postprocess.py`：shot boundary / motion peak 吸附、短段修复、EMA 边界平滑；无可训练参数。

验证：本地和远端 `py_compile` 通过；本地 route smoke 通过；远端多尺度 cache 生成 `92 rows / 41 sources`，source-macro oracle headroom `+0.1317`，bootstrap 95% CI `[+0.1044,+0.1613]`。该数值只用于候选空间诊断，未使用 426 官方测试集或官方回分。

T2 当前状态：`207/300`，`checkpoint_200` 已保存，最近 20 step 的 reward `0.2895`、margin `0.0037`、参数更新比 `2.36e-4`；进程仍在运行。
