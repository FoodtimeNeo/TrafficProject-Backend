# 道路事故风险模型对比与选择

这份文档回答两个问题：

1. 为什么初版部署模型用了 CatBoost，而不是其他模型？
2. 是否存在更合适、更前沿的模型？

结论先说：**初版使用 CatBoost 主要是沿用旧项目的模型家族，并不是因为对比实验证明它最优。完成对比后，当前部署模型已切换为 XGBoost；本轮又补跑了 MLP、FT-Transformer、TabM、TabNet 四类深度表格模型，均未超过 XGBoost，因此最终选定 XGBoost。** XGBoost 在这份 NYC 2024 真实数据、同一时间切分上取得了最好的验证 AUC 和测试 AUC/AP。前沿模型里，TabICLv2 在 10k 小样本子集上表现最好，但 CPU 上无法承担完整 164k 训练上下文；TabM 在全量数据上明显弱于 GBDT；TabPFN v2 的标准适用规模是 10k 行级，不适合本任务。

## 1. 实验设置

任务和特征与线上模型完全一致：

- 任务是预测一条 NYC 道路段在**下一个 15 分钟**是否至少发生 1 起真实可报告事故。
- 数据是真实 NYC 2024 事故 + NYC Street Centerline + Open-Meteo 天气，采用 1:5 case-control 样本。
- 时间切分：特征时间 1–4 月训练（164,586 行）、5 月验证（46,128 行）、6 月测试（44,832 行）。
- 26 个可迁移特征：道路几何/限速/车道/节点度/道路类型、时间周期、天气；不使用经纬度、borough 或历史事故数。
- 全量模型对比以**验证 AUC**做模型选择，6 月测试只在选定后评估；指标是 case-control 样本指标，base precision 为 0.16667。
- 选型以验证 AUC 和测试 AUC/AP 为主；CPU 推理速度单独测量，见 [ROAD_RISK_INFERENCE_SPEED.md](ROAD_RISK_INFERENCE_SPEED.md)。

机器配置：AMD Ryzen 9 7945HX，32 逻辑线程，CPU-only PyTorch 环境。
实验软件版本：xgboost 3.4.1、lightgbm 4.7.0、catboost 1.2.10、torch 2.13.0+cpu、tabm 0.0.3、tabicl 2.2.1、pytorch-tabnet 4.1.0。

## 2. 全量数据对比

![Full-data model comparison](figures/road_risk_model_comparison.png)

| 模型 | Val AUC | Test AUC | Test AP | Top-10% precision | Top-10% lift | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **XGBoost** | **0.74575** | **0.74207** | **0.36762** | 0.43889 | 2.63336 | depth 8, lr 0.03 |
| LightGBM | 0.74502 | 0.74119 | 0.36703 | **0.44202** | **2.65210** | leaves 127, lr 0.03 |
| HistGradientBoosting | 0.73954 | 0.73844 | 0.36250 | 0.43176 | 2.59054 | sklearn 默认 |
| CatBoost | 0.74025 | 0.73837 | 0.36244 | 0.43443 | 2.60660 | 调参后最佳 |
| RandomForest | 0.73674 | 0.73270 | 0.35855 | 0.43376 | 2.60259 | 300 棵树 |
| TabM | 0.72725 | 0.72382 | 0.34304 | 0.40165 | 2.40990 | ICLR 2025；25 epochs |
| MLP | 0.72361 | 0.72024 | 0.33976 | 0.39987 | 2.39920 | 3 层 MLP；早停 |
| FTTransformer | 0.72035 | 0.71860 | 0.33688 | 0.39429 | 2.36574 | 2 层 FTT；15 epochs |
| TabNet | 0.71565 | 0.71549 | 0.33086 | 0.39987 | 2.39920 | 3 steps；早停 |
| LogisticRegression | 0.68344 | 0.67650 | 0.29489 | 0.36285 | 2.17707 | 标准线性基线 |

关键点：

- XGBoost 的验证 AUC、测试 AUC、测试 AP 都最高；LightGBM 略低但训练快，并且 top-10% precision/lift 略高。
- CatBoost 在四组调参配置中最好的验证 AUC 是 0.74025，低于 XGBoost 和 LightGBM。
- 初版未调参的 CatBoost 测试 AUC 是 0.73416；即使调参后也只有 0.73837。
- 四类深度模型（TabM、MLP、FTTransformer、TabNet）的测试 AUC 在 0.71549–0.72382 之间，均低于 XGBoost；其中 TabM 的 AUC 最高，但 AP 仍只有 0.34304。
- 线性基线明显更弱，说明道路、天气、时间与风险之间存在明显非线性。

### 2.1 GBDT 调参摘要

LightGBM、CatBoost、XGBoost 各跑了 4 组轻量参数（共 12 组）。验证 AUC 最好的一组：

| 模型 | 最佳参数 | Best iteration | Val AUC | Test AUC |
|---|---|---:|---:|---:|
| XGBoost | max_depth=8, learning_rate=0.03, min_child_weight=1 | 603 | **0.74575** | **0.74207** |
| LightGBM | num_leaves=127, learning_rate=0.03, min_child_samples=20 | 370 | 0.74502 | 0.74119 |
| CatBoost | depth=6, learning_rate=0.03, l2_leaf_reg=10 | 1806 | 0.74025 | 0.73837 |

完整调参结果在 `data/risk/model_tuning_gbdt.json`。

### 2.2 深度表格模型

同一数据、同一 26 特征、同一时间切分下补训了四类深度模型：

- **MLP**：3 层 MLP（BatchNorm + 两个隐藏层 256/128 + dropout 0.1），早停。
- **FTTransformer**：特征 tokenizer + CLS token + 2 层 Transformer encoder，d_model=64、4 heads、FFN 128、dropout 0.1，最多 15 个 epoch。
- **TabM**：ICLR 2025 的参数高效 MLP 集成，k=16、2 个 block、d_block=128，25 个 epoch。
- **TabNet**：n_d=n_a=16、n_steps=3，最多 20 个 epoch，提前停止。

四者均在同一训练集上训练、用 5 月验证集早停、在 6 月测试集评估。训练成本明显高于 GBDT；其中 TabM/FTTransformer/TabNet 本轮是并行训练的，墙钟时间包含资源竞争，因此本报告不把它们作为训练速度的公平对比。模型实现见 `training/risk/train_deep_risk_models.py`；深度模型权重为本地训练产物，可由该脚本重新生成，不随仓库提交。四类深度模型的测试 AUC/AP 均未超过 XGBoost。

## 3. 前沿模型试验

### 3.1 为什么是 TabICLv2 和 TabM

- **TabICLv2**：2025/2026 的开放表格基础模型，使用 in-context learning，不走传统“训练一个模型”的路径。官方描述强调无需调参，覆盖大规模表格数据，且可以用 CPU/磁盘 offload 扩展到很大样本。项目：[soda-inria/tabicl](https://github.com/soda-inria/tabicl)，文档：[tabicl.readthedocs.io](https://tabicl.readthedocs.io/en/latest/)。
- **TabM**：ICLR 2025 的表格深度学习方法，用参数高效集成（BatchEnsemble 风格的 MLP 集成）提升深度表格模型；项目：[yandex-research/tabm](https://github.com/yandex-research/tabm)，论文：[arXiv:2410.24210](https://arxiv.org/abs/2410.24210)。
- **TabPFN v2**：Nature 2025 的表格基础模型，官方适用规模约为 **最多 10,000 行、500 个特征**。[Nature 论文](https://www.nature.com/articles/s41586-024-08328-6)。本任务训练集有 164,586 行，CPU 版本的 TabPFN 也有更低的默认上限，因此没有强行作为主对比，避免把“小数据模型”用在错误的数据规模上。
- **GSNet**：旧项目的 20×20 城市网格时空图模型，输入是网格×通道×时间序列，输出整张风险图；与这里的“路段×15 分钟二分类”不是同一个任务，不能在同一张表里公平比较。

### 3.2 小样本子集上的前沿模型对比

因为 TabICL 的关键操作是推理时的 in-context 注意力，CPU 上直接放 164k 训练上下文不现实。因此单独做了一个**明确标注的小样本实验**：从原训练集抽 10,000 行、验证集抽 2,000 行、测试集抽 2,000 行，所有模型都在同一子集上训练/评估，特征和时间切分不变。

![Small-sample frontier comparison](figures/road_risk_frontier_small_comparison.png)

| 模型 | Test AUC | Test AP | Top-10% precision | Top-10% lift |
|---|---:|---:|---:|---:|
| **TabICLv2** | **0.73043** | **0.38236** | **0.42500** | **2.46377** |
| CatBoost | 0.71914 | 0.36035 | 0.40000 | 2.31884 |
| TabM | 0.71111 | 0.35396 | 0.39000 | 2.26087 |
| XGBoost | 0.70746 | 0.34878 | 0.40000 | 2.31884 |
| HistGradientBoosting | 0.70687 | 0.35036 | 0.38000 | 2.20290 |
| RandomForest | 0.70557 | 0.35449 | 0.40500 | 2.34783 |
| LightGBM | 0.70318 | 0.34899 | 0.39500 | 2.28986 |
| LogisticRegression | 0.69688 | 0.32870 | 0.39000 | 2.26087 |

在这个 10k 子集上，TabICLv2 的 AUC/AP 最好；但代价是：

- TabICLv2 使用 8 个 estimators，10k 训练上下文，预测 2,000 行测试数据耗时 **79.98 秒**（CPU）；GBDT 的推理是毫秒级。
- TabICLv2 的 `fit()` 只保存数据，真正的计算发生在 `predict()`；因此 0.79 秒的 fit 时间不能当成“训练成本”。
- 2,000 行测试子集只有 345 个正样本，AUC 差值本身有抽样噪声；子集结果不能和上表的全量测试结果直接比较。
- 若要评估完整 164k 上下文，官方建议 GPU；本机 PyTorch 是 CPU-only，因此没有把 TabICL 强行作为“全量已训练模型”汇报。

### 3.3 结论：前沿模型是否更合适

- **如果只看 10k 小样本准确性**：TabICLv2 是这次对比里最好的，说明它值得在 GPU 环境、更大上下文上继续试。
- **如果看当前可部署性**：完整数据上的 XGBoost（AUC 0.74207）仍是更实际的选择；本轮 MLP/FTTransformer/TabM/TabNet 也没有超过 XGBoost，TabICL 的 CPU 推理成本、模型体积和上下文数据存储都不适合当前服务。
- 如果后续有 GPU 推理环境，可以追加一个“TabICLv2 + 更大上下文 / 完整训练集”实验；那将改变生产选型，但不改变目前“CatBoost 不是最优”的结论。

## 4. 为什么之前用 CatBoost

初版选择 CatBoost 的原因是工程上的，而不是实验上的：

- 旧 SummerProject2026 的线上风险模型就是 CatBoost，新实现最初沿用了同一模型家族；
- CatBoost 对类别特征、缺失值、小中型表格数据通常稳健，代码接入成本低；
- 当时先完成了“假数据→真实数据”的任务重构，模型选型对比还没有展开。

完成这次对比后，这个理由不再充分：

- 本任务特征已经编码成数值，CatBoost 的类别特征优势没有发挥空间；
- 同一数据、同一时间切分下 XGBoost 的验证/测试 AUC 和 AP 都更高，训练时间约为 CatBoost 的 1/4；
- LightGBM 与 XGBoost 非常接近，训练更快，可作为部署备选。

因此**当前部署模型已经切换为 XGBoost**。

## 5. 落地改动

- 生产模型文件：`models/road_risk/nyc_road_risk_15min.ubj`（XGBoost 原生格式）；旧 `.cbm` 已移除。
- 模型卡：`configs/nyc_road_risk_model.json`，现在记录 XGBoost 验证/测试指标、特征顺序、case-control 采样率。
- 运行时：`yolobase/risk/road.py` 的 `RoadRiskModel` 改为加载 XGBoost 模型；API 输出字段不变。
- 训练：`training/risk/train_nyc_road_risk.py` 改为 XGBoost，默认使用本次验证最优参数（depth 8、lr 0.03）。
- 依赖：运行时 `requirements-base.txt` 用 `xgboost>=2.0.0` 替换 CatBoost；对比实验依赖单独放在 `training/risk/requirements-experiments.txt`。
- 测试：风险测试改为检查 XGBoost 模型，当前 10 个风险测试全部通过。
- 指标（2024 年 1–4 月训练、5 月验证、6 月测试）：验证 AUC 0.74575；测试 AUC 0.74207、AP 0.36762、top-10% lift 2.63336。
- 推理速度：完整 CPU 推理结果见 [ROAD_RISK_INFERENCE_SPEED.md](ROAD_RISK_INFERENCE_SPEED.md)。XGBoost 在 10k 行批次上约 20 ms、33 条道路的小请求约 1 ms；它并非所有模型里最快，但精度最高且延迟远低于 15 分钟风险更新周期，**最终选定 XGBoost**。

## 6. 局限

- 指标来自单一的 6 月时间切分和 1:5 case-control 样本；不能当成全路段总体事故概率，也不等于北京本地精度。
- 这是跨城市特征迁移模型；沙盘道路无真实事故标签，只能给出相对风险排序/先验。
- MLP、FTTransformer、TabM、TabNet 只各跑了一组较合理的配置；TabICL 只在 10k 子集上做了 CPU 实验；没有做大规模 AutoML 搜索。
- 没有加入 GSNet，因为任务输入/输出粒度不同；也没有把 TabPFN 强行套到 164k 行数据上。
- XGBoost 相对 LightGBM 的 AUC 优势很小；LightGBM/MLP 在部分批次上更快，但当前按验证 AUC、测试 AUC/AP 和整体部署性选择 XGBoost。

## 7. 复现

```powershell
python -m pip install -r training/risk/requirements.txt
python -m pip install -r training/risk/requirements-experiments.txt

python training/risk/train_nyc_road_risk.py --feature-set transferable
python training/risk/compare_road_risk_models.py
python training/risk/tune_road_risk_gbdt.py
python training/risk/compare_frontier_models.py
python training/risk/make_model_comparison_plot.py
python training/risk/train_deep_risk_models.py
python training/risk/benchmark_inference_speed.py
```

原始结果：

- `data/risk/model_tuning_gbdt.json`
- `data/risk/model_comparison_full_no_tabm.json`
- `data/risk/model_comparison_frontier_small.json`
- `data/risk/deep_model_results.json`
- `data/risk/inference_speed_benchmark.json`

## 8. 参考

- Gorishniy et al. *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025. [arXiv:2410.24210](https://arxiv.org/abs/2410.24210)
- Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021. [arXiv:2106.11959](https://arxiv.org/abs/2106.11959)
- Arik & Pfister. *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021. [arXiv:1908.07442](https://arxiv.org/abs/1908.07442)
- Qu et al. *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*. ICML 2025. [arXiv:2502.05564](https://arxiv.org/abs/2502.05564)
- Qu et al. *TabICLv2: A better, faster, scalable, and open tabular foundation model*. [arXiv:2602.11139](https://arxiv.org/abs/2602.11139)
- TabICLv2 documentation: [tabicl.readthedocs.io](https://tabicl.readthedocs.io/en/latest/)
- Hollmann et al. *Accurate predictions on small data with a tabular foundation model*. Nature, 2025. [Link](https://www.nature.com/articles/s41586-024-08328-6)
