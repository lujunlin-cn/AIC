# Video-ORA-9B 强化学习增分计划（2026-10-20）

> 2026-10-21 训练方法细化见 [videoora_rl_training_method_20261021.md](videoora_rl_training_method_20261021.md)。特别是 temporal LoRA 先按 source-held-out 选 winner，再 merge 进 base；最终参数清单不保留训练候选。

## 目标

以 `VideoORA_42.48_复现包.zip` 的冻结 Video-ORA-9B + portrait/vertical 几何 LoRA 为行为基线，在不使用比赛测试标签、官方回分反推信息或测试集伪标签的前提下，用公开/已授权数据训练 RL adapter，争取提升官方 Score。

当前阶段只准备资产和代码，不在 PRO6000 启动 GPU 任务。

## 固定基线

- 主干：`OraRL/Video-ORA-9B@fc14c214ed1161ad05a7911740b0f6be89d1b6b9`。
- 运行时：compact 输出头、真实 PTS、30 秒窗/5 秒重叠/64 帧/640 输入、原生时间回答、2fps 构图锚点、最大合法窗口、平滑和主体覆盖 QP。
- 空间 adapter：A（LIVE-YT 9:16 横向中心）与 B（GNMC 16:9 纵向中心），两者按几何路线二选一，不相加。
- 训练/部署总推理参数上限：`<=9B`；最终清单必须包含主干、adapter、buffer 和任何辅助模型。

## RL 顺序

### S0：复现合同与数据准备

1. 在 PRO6000 磁盘完成主干下载、compact 重建和 LoRA/包哈希核验。
2. 解包并运行 `verify_package.py`、`self_test.py`；安装与包声明一致的 Python/Transformers/PEFT 环境。
3. 只用公开或已授权数据重建数据 manifest，建立 source-level train/dev split。
4. 冻结基线输出、prompt、解码温度、锚点预算、后处理参数和随机种子，形成 `BASELINE_VIDEOORA_42_48`。

### S1：空间 RL（第一主线）

空间目标有真实构图监督，先训练独立 adapter 副本，不改变时间定位。

- A 臂：LIVE-YT 人工 9:16 crop，奖励横向中心和最终 `[x,y,w]` crop IoU。
- B 臂：GNMC 人工 16:9 crop，奖励纵向中心和最终 crop IoU。
- 每个样本生成 K 个结构化中心候选；非法 JSON、越界、非最大窗口直接负奖励。
- 奖励组成：
  - `IoU(native_crop, ground_truth_crop)` 为主项；
  - 主体覆盖不下降、镜头速度和边界合法性为约束项；
  - 对原 SFT policy 加 KL 惩罚，避免小数据 RL 破坏 Video-ORA 的视觉先验。
- 算法：先做可复现的 group-relative policy gradient/GRPO；只更新当前几何 LoRA，主干、视觉塔、词表和时间路径冻结。
- 每个 adapter 独立做 source-held-out bootstrap；只有两个几何域都不下降且至少一个域稳定提升，才进入组合推理。

### S2：时间 RL（条件主线）

只有 S1 通过后才开始。时间奖励只来自公开/授权时间标注：PHD2/GIF、YouTube Highlights 等，并保留用户观察过程、soft vote 和未观察 mask；不能把未选区间自动当硬负例。

- 保持当前空间输出完全固定；只训练一个 temporal adapter 副本。
- 候选动作为原生事件的左移/右移/边界扩展/收缩/空事件，奖励使用公开 dev 的视频宏平均连续 F 或等价 frame-level soft-F。
- 加强事件完整性、空视频校准和长度先验的 KL/contract 约束；不使用官方 426 的任何标签、分数拟合或逐视频策略。
- 若 source-held-out 提升不稳定，立即关闭时间 RL，回退 S0 时间基线。

### S3：组合与提交验证

1. 为 A/B/temporal adapter 生成独立 checkpoint、参数清单、SHA256 和配置。
2. 固定一个组合候选，重新执行完整 426 授权输入推理；核验 JSONL、frame、PTS、crop、参数字段和 ZIP 往返。
3. 只在用户明确要求时上传；官方回分只作为最终评估，不回流训练奖励或调参。
4. 与冻结 42.48 行为基线及项目现役候选做同口径比较，登记官方分、上传 SHA 和失败案例。

## 数据与传输计划

目标根目录：`/root/autodl-tmp/videoora42/`。

- `models/original/`：固定 revision 的原始 8 分片、config、tokenizer；目标机用 `hf-mirror.com` 下载。
- `models/compact/`：由原始分片在目标机执行包内 `rebuild_compact.py` 生成。
- `package/`：复现包 ZIP 和解包后的代码/LoRA。
- `data/public_context/`：源机 `ora4b32_S1_PUBLIC_20261020_v2` 中已抽取的 411MB context 特征、train/dev/audit 清单和 source 脚本。
- `data/public_raw/`：同一公开资产的 `migration_raw_assets.tar` 与 inventory，作为可选原始数据包；默认 RL 不直接把其中所有数据混合训练。
- `data/manual/`：源机 `ora4b32_S1_MANUAL_20261020_v1` 的已授权人工标注和公开视频片段，先做哈希清单再传输。
- `experiments/`：RL 配置、日志、checkpoint 和指标。

明确排除：源机 `ora4b32_OFFICIAL_CK51_20261020_v1` 的 official cache/assets、任何比赛测试视频/标签/预测、官方回分推断文件；这些不能进入 RL 训练或奖励构造。

## 验收门

- 资产：每个分片和 tar 包 SHA256 与源端清单一致；没有 `.incomplete` 文件冒充完成。
- 运行时：包 self-test、compact loader、LoRA hash、单步真实梯度/权重变化和一段公开视频端到端通过。
- RL：每个实验固定 seed、source split、reward 版本、prompt 版本、KL 系数、候选数 K 和参数清单；单次训练带 `<12h` timeout 和 recoverable checkpoint。
- 晋级：公开 source-held-out 指标提升必须有 paired bootstrap 下界为正；否则不制作官方候选。
