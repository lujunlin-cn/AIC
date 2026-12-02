# Video-ORA-9B 空间构图 SFT

在公开 LIVE-YT-VC 的人工构图框上监督微调两路 LoRA。一路从原图预测裁剪中心，另一路从转置视角学习另一条轴上的构图。两路训练共享冻结的 Video-ORA-9B 基座，各跑 1,400 步，批量大小为 8。[训练入口](train_full.py) · [LoRA 配置与路由](method/model_io.py)

## 留出评估

训练与评估按源视频划分为 1,600 和 200 个视频。用原图像素构造最大可行裁剪窗，计算与人工框的 IoU，再按视频做宏平均。区间来自按视频配对的 bootstrap。[原图视角](evidence/arm_a_summary.json) · [转置视角](evidence/arm_b_summary.json)

| 视角 | 评估帧数 | 基线适配器 | 重训适配器 | 差值与 95% CI |
| --- | ---: | ---: | ---: | --- |
| 原图 | 1,200 | 0.607452 | 0.627236 | +0.019784 [0.007743, 0.032584] |
| 转置 | 2,000 | 0.460591 | 0.586134 | +0.125542 [0.105702, 0.145890] |

10 月的 426 视频评测中，两路重训适配器与构图后处理组成的完整系统取得 42.74 分，对照完整系统为 42.49 分。11 月的 890 视频评测沿用这两套适配器，加入真实时间戳对齐、人类偏好示例、最小贝叶斯风险选择、音频与候选比较，完整系统从 44.65 升至 46.00 分。[同批次成绩、覆盖和产物哈希](evidence/competition_results.json)

## 训练入口

复跑历史实验需要自行准备 LIVE-YT-VC、原始划分使用的 `legacy_train_a.json` 和 B 路依赖的历史 portrait adapter。训练基座使用 147,456 行输出头。[基座下载](tools/download_base.py) · [训练基座重建](tools/rebuild_compact.py) · [资产哈希与版本](method/MODEL_FREEZE.json)

```bash
cd videoora_spatial_sft
python -m pip install -r requirements.txt
export VIDEOORA_LEGACY_TRAIN=/path/to/legacy_train_a.json
export VIDEOORA_REFERENCE_PORTRAIT=/path/to/reference/portrait
./prepare_live.sh /path/to/LIVE-YT-VC /path/to/prepared-data
./train.sh /path/to/training-compact /path/to/prepared-data /path/to/new-runs
```

`eval_public.py` 读取留出集标签和适配器的原始回答缓存，重算逐视频 IoU 和配对区间。原图视角使用 `--arm a --baseline a:default --candidate a:new_a`，转置视角使用 `--arm b --baseline b:other_geometry --candidate b:new_b`。这里保存聚合指标、算法源码和配置，逐样本数据、缓存、比赛提交件与权重由原实验资产保存。[评估入口](eval_public.py)
