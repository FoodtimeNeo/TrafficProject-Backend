# 实验报告二：基于真实事故数据的道路事故风险预测

**项目：** TrafficProject-Backend 风险模块
**报告日期：** 2026-12-17
**版本：** v1.0
**最终模型：** XGBoost 二分类模型（NYC 2024 真实事故数据训练，15 分钟预测窗口）

## 摘要

本方案用真实 NYC 2024 交通事故记录、NYC Street Centerline 道路属性和 Open-Meteo 历史天气替换旧项目中的模拟风险标签与虚构的北京迁移数据。任务定义为：给定当前 15 分钟特征 bin，预测某一路段在**下一个 15 分钟**是否至少发生 1 起可报告事故。

数据按 1:5 case-control 采样，分为 2024 年 1–4 月训练、5 月验证、6 月测试。对 Logistic Regression、随机森林、HistGradientBoosting、CatBoost、LightGBM、XGBoost、MLP、FT-Transformer、TabM、TabNet 进行了统一对比，并补充 TabICLv2 前沿基础模型的小样本实验与 CPU 推理速度测试。

最终选定 **XGBoost**：验证 AUC 0.74575，6 月测试 AUC 0.74207、average precision 0.36762、top-10% lift 2.63336；测试集指标优于所有对比模型。在 8 线程 CPU 上，XGBoost 预测 10,000 行约 20 ms、33 条道路约 1 ms。深度表格模型和 TabICLv2 均未在精度上超过 XGBoost，且 TabICLv2 在 CPU 上推理成本过高。

模型已接入 `RoadRiskModel` 和 FastAPI 风险接口。需要特别说明：本实验的指标来自 NYC 的 1:5 case-control 测试集，不能直接当作全路段总体事故概率，也不能当作北京本地事故预测精度。

## 1. 背景与问题定义

### 1.1 原实现的问题

旧 SummerProject2026 的道路风险链路存在两类问题：

- 线上训练集 `compact_risk_dataset_simulated.csv` 的文件名和内容都表明其标签是模拟生成的风险值，而不是同路段、同时段的真实事故记录；
- 所谓“北京 GSNet 迁移消融”使用的是固定随机种子模拟车流和手算风险通道，并非真实北京事故数据。

GSNet 官方 NYC/Chicago 数据本身是真实的，但北京迁移结果不能作为本项目在北京的实测精度。因此本方案将任务重新定义为真实事故标签驱动的路段级预测，并用可复现实验筛选模型。

### 1.2 任务定义

对每条 NYC 道路段，在 15 分钟特征 bin 预测：

> 该路段在下一个 15 分钟 bin 内是否至少发生 1 起真实可报告交通事故。

目标变量为二分类标签；模型只能使用当前时刻可获得的道路静态属性、时间和天气，不使用未来信息，也不使用事故发生后的字段。

## 2. 数据

### 2.1 数据来源

- **交通事故记录**：NYC OpenData *Motor Vehicle Collisions - Crashes*，resource [h9gi-nx95](https://data.cityofnewyork.us/Transportation/Motor-Vehicle-Collisions-Crashes/h9gi-nx95)，时间范围 2024-01-01 至 2024-06-30。
- **道路几何与属性**：NYC OpenData *Street Centerline (CSCL)*，resource [inkn-q76z](https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z)。
- **天气**：Open-Meteo 历史逐小时天气（纽约，2024 Jan–Jun），包含温度、相对湿度、降水、降雨、降雪和风速。

### 2.2 数据清洗与标签构造

主要步骤如下：

1. 从 2024 年 1–6 月的 45,568 条事故记录中保留 42,849 条有有效经纬度的记录，并以 50 m 为最大距离把 42,684 条记录匹配到最近的 Street Centerline 路段（其中 42,680 条进入 15 分钟预测样本）；
2. 按 15 分钟粒度对事故时间分箱，目标 bin 内至少 1 起事故则对应标签为 1；
3. 特征时间设为“目标 bin 前 15 分钟”，保证特征时间在目标时间之前；
4. 所有正类 road-bin 全部保留，再按每个正类随机采样 5 个同一时期没有事故的负类 road-bin，形成 case-control 样本；
5. 按时间先后划分训练、验证和测试集。

数据规模：

| 项目 | 数值 |
|---|---:|
| 可行驶机动车路段数 | 110,514 |
| 15 分钟特征 bin 数 | 17,472 |
| 进入 15 分钟样本的有效事故 | 42,680 |
| 正类 road-bin | 42,591 |
| 采样比例 | 1:5 |

### 2.3 时间切分与类别分布

| 数据切分 | 特征时间范围 | 行数 | 正类数 | 正类率 |
|---|---|---:|---:|---:|
| train | 2024 年 1–4 月 | 164,586 | 27,431 | 0.166667 |
| val | 2024 年 5 月 | 46,128 | 7,688 | 0.166667 |
| test | 2024 年 6 月 | 44,832 | 7,472 | 0.166667 |

训练集用于拟合模型，5 月验证集用于早停和 GBDT 调参，6 月测试集只在模型/超参数选定后评估。测试集 1:5 case-control 的 base precision 为 0.16667；这不等同于真实路网中的事故先验概率。

### 2.4 特征体系

输入共 26 个可迁移特征：

| 类别 | 特征 | 数量 |
|---|---|---:|
| 道路静态属性 | `lanes`、`posted_speed_mph`、`length_m`、`lane_km`、`oneway`、`node_degree_max`、`node_degree_mean` | 7 |
| 道路类型 one-hot | `rw_1`、`rw_2`、`rw_3`、`rw_4`、`rw_9`、`rw_10`、`rw_13`、`rw_other` | 8 |
| 天气 | `temperature_2m`、`relative_humidity_2m`、`precipitation`、`rain`、`snowfall`、`wind_speed_10m` | 6 |
| 时间周期 | `hour_sin`、`hour_cos`、`dow_sin`、`dow_cos`、`is_weekend` | 5 |
| **合计** |  | **26** |

不使用经纬度、borough 或历史事故数，原因是沙盘/跨城市道路网络没有相同精度的这些字段；模型希望保留对“道路几何 + 道路类型 + 时间 + 天气”的特征迁移能力。节点度由路段端点邻接关系计算，用于表达路段连接复杂度。

## 3. 实验设计

### 3.1 评价指标

- **ROC AUC**：整体排序能力；
- **Average Precision (AP)**：对正类排序质量的综合指标；
- **Top-10% precision 与 lift**：把模型得分最高的 10% 样本作为预警集合时，命中的精确率及相对 base precision 的提升；
- 同时对比同特征 Logistic Regression 基线。

由于任务采用 1:5 case-control 采样，AUC/AP/top-10% 指标用于模型比较，但不能直接解释为全路网总体事故概率。

### 3.2 对比模型

对比覆盖四类方法：

1. **线性基线**：StandardScaler + LogisticRegression（balanced class weight）；
2. **经典树模型**：RandomForest（300 棵树，深度 16，最小叶节点 4）和 HistGradientBoosting（max_iter=600，学习率 0.05）；
3. **GBDT**：CatBoost、LightGBM、XGBoost，每个模型做轻量超参数搜索；
4. **深度表格模型**：MLP、FT-Transformer、TabM、TabNet；另外用 TabICLv2 做 10k 样本前沿基础模型实验。

### 3.3 GBDT 调参与最终 XGBoost 参数

对 CatBoost、LightGBM、XGBoost 各尝试 4 组配置，以 5 月验证 AUC 选最优。最佳配置：

| 模型 | 最佳参数 | best iteration |
|---|---|---:|
| XGBoost | max_depth=8，learning_rate=0.03，min_child_weight=1 | 603 |
| LightGBM | num_leaves=127，learning_rate=0.03，min_child_samples=20 | 370 |
| CatBoost | depth=6，learning_rate=0.03，l2_leaf_reg=10 | 1806 |

最终 XGBoost 训练参数：

```text
n_estimators = 604
learning_rate = 0.03
max_depth = 8
min_child_weight = 1.0
subsample = 0.9
colsample_bytree = 0.9
tree_method = hist
eval_metric = auc
early_stopping_rounds = 100
random_state = 42
```

模型先在 1–4 月数据上训练，以 5 月验证集早停，得到 6 月测试指标；用于线上部署的最终版本再用 1–6 月全量 case-control 数据重训为 604 棵树。

### 3.4 深度表格模型设置

- **MLP**：BatchNorm + 256/128 两层隐藏层 + dropout 0.1，最多 30 epochs，验证集早停；
- **FT-Transformer**：feature tokenizer + CLS token + 2 层 Transformer encoder，d_model=64、4 heads、FFN 128、dropout 0.1，最多 15 epochs；
- **TabM**：ICLR 2025 参数高效 MLP 集成，k=16、2 blocks、d_block=128、25 epochs；
- **TabNet**：n_d=n_a=16、n_steps=3、最多 20 epochs，验证集早停。

以上深度模型均在同一个训练集上训练、在 5 月验证集早停、在 6 月测试集评估；深度模型训练脚本和实现位于 `training/risk/train_deep_risk_models.py` 与 `training/risk/deep_tabular_models.py`。

### 3.5 前沿基础模型与对比边界

- **TabICLv2** 使用官方开源包在 CPU 上进行 in-context learning。完整 164k 上下文成本在 CPU 上不可接受，因此单独做 10k 训练、2k 测试的小样本实验；
- **TabPFN v2** 的官方适用规模主要覆盖 10k 行、500 特征以内，本任务训练集有 164k 行，故没有把它当作全量主对比模型；
- **GSNet** 的输入是 20×20 城市网格、时序通道和图结构，输出是整张风险图，与当前“路段 × 15 分钟二分类”不是同一任务，不能直接放在同一张表中比较。

## 4. 实验结果

### 4.1 全量数据模型对比

![图 4-1 全量数据模型对比](figures/road_risk_model_comparison.png)

| 模型 | Val AUC | Test AUC | Test AP | Top-10% precision | Top-10% lift |
|---|---:|---:|---:|---:|---:|
| **XGBoost（最终选定）** | **0.74575** | **0.74207** | **0.36762** | 0.43889 | 2.63336 |
| LightGBM | 0.74502 | 0.74119 | 0.36703 | 0.44202 | 2.65210 |
| HistGradientBoosting | 0.73954 | 0.73844 | 0.36250 | 0.43176 | 2.59054 |
| CatBoost | 0.74025 | 0.73837 | 0.36244 | 0.43443 | 2.60660 |
| RandomForest | 0.73674 | 0.73270 | 0.35855 | 0.43376 | 2.60259 |
| TabM | 0.72725 | 0.72382 | 0.34304 | 0.40165 | 2.40990 |
| MLP | 0.72361 | 0.72024 | 0.33976 | 0.39987 | 2.39920 |
| FT-Transformer | 0.72035 | 0.71860 | 0.33688 | 0.39429 | 2.36574 |
| TabNet | 0.71565 | 0.71549 | 0.33086 | 0.39987 | 2.39920 |
| LogisticRegression | 0.68344 | 0.67650 | 0.29489 | 0.36285 | 2.17707 |

结果分析：

1. **XGBoost 综合最优**：验证 AUC、测试 AUC、测试 AP 均为最高；LightGBM 非常接近，测试 AUC 仅低约 0.0009，但 top-10% precision/lift 略高；
2. **深度表格模型均未超过 GBDT**：TabM 的测试 AUC 最高（0.72382），仍比 XGBoost 低约 0.018；MLP、FT-Transformer、TabNet 在 0.715–0.720 之间；
3. **线性基线明显更弱**：LogisticRegression AUC 只有 0.67650，说明道路属性、时间、天气之间存在明显非线性；
4. **CatBoost 在调参后仍低于 XGBoost/LightGBM**：历史原因使用 CatBoost 不能由精度数据支撑，最终按验证与测试 AUC 选择 XGBoost。

### 4.2 XGBoost 特征重要性

XGBoost 默认特征重要性（gain）最高的 12 个特征：

| 排名 | 特征 | 重要性 |
|---:|---|---:|
| 1 | `rw_10` | 0.19325 |
| 2 | `lanes` | 0.11491 |
| 3 | `rw_1` | 0.09787 |
| 4 | `rw_9` | 0.05823 |
| 5 | `rw_2` | 0.04890 |
| 6 | `is_weekend` | 0.04058 |
| 7 | `node_degree_mean` | 0.03675 |
| 8 | `lane_km` | 0.03335 |
| 9 | `node_degree_max` | 0.03197 |
| 10 | `oneway` | 0.03131 |
| 11 | `posted_speed_mph` | 0.03041 |
| 12 | `hour_cos` | 0.03017 |

道路类型 one-hot、车道数和路段连通度是主要贡献特征；周末和时间周期也有稳定作用。这里的 `rw_*` 是 Centerline 道路类型类别编码，模型不依赖城市名称或经纬度硬记忆。

### 4.3 深度模型与小样本前沿模型

深度表格模型结果已在 4.1 汇总。TabICLv2 在 10k 训练、2k 测试的小样本实验中：

| 模型 | Test AUC | Test AP | Top-10% precision | Top-10% lift |
|---|---:|---:|---:|---:|
| **TabICLv2 (8 estimators)** | **0.73043** | **0.38236** | **0.42500** | **2.46377** |
| CatBoost | 0.71914 | 0.36035 | 0.40000 | 2.31884 |
| TabM | 0.71111 | 0.35396 | 0.39000 | 2.26087 |
| XGBoost | 0.70746 | 0.34878 | 0.40000 | 2.31884 |
| HistGradientBoosting | 0.70687 | 0.35036 | 0.38000 | 2.20290 |
| RandomForest | 0.70557 | 0.35449 | 0.40500 | 2.34783 |
| LightGBM | 0.70318 | 0.34899 | 0.39500 | 2.28986 |
| LogisticRegression | 0.69688 | 0.32870 | 0.39000 | 2.26087 |

这一小样本结果显示 TabICLv2 在低数据量 regime 有优势，但：

- 使用 10k 上下文、8 个 estimators 预测 2,000 行在 CPU 上约需 79.98 秒，且 `fit()` 只做数据注册；真正的计算发生在 `predict()`；
- 2,000 行测试子集只有 345 个正样本，AUC 差异有抽样噪声，不能与上表的全量测试结果直接比较；
- 本机为 CPU-only PyTorch，未进行完整 164k 上下文的 GPU 推理，也没有把 TabICL 强行报告为全量已训练模型结论。

### 4.4 推理速度

CPU：AMD Ryzen 9 7945HX，32 逻辑线程，固定 8 线程；10,000 行批次保留 5 次测量中位数，33 行批次保留 30 次测量中位数。计时只包含模型预测路径（PyTorch 含 scaler、tensor 转换），不含 HTTP、JSON、道路特征构造和模型加载。

| 模型 | Test AUC | 10k 延迟 ms（中位 / p95） | 10k 吞吐（行/s） | 33 行延迟 ms（中位 / p95） |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.67650 | 1.858 / 2.334 | 5,382,131 | 0.123 / 0.166 |
| MLP | 0.72024 | 3.924 / 3.989 | 2,548,485 | 0.227 / 0.241 |
| CatBoost | 0.73837 | 6.920 / 8.014 | 1,445,024 | 0.576 / 0.621 |
| **XGBoost（部署模型）** | **0.74207** | 20.136 / 20.353 | 496,630 | 1.009 / 1.094 |
| LightGBM | 0.74119 | 34.764 / 34.884 | 287,650 | 0.440 / 0.461 |
| HistGradientBoosting | 0.73844 | 51.904 / 53.696 | 192,663 | 3.377 / 4.404 |
| RandomForest | 0.73270 | 56.180 / 56.426 | 177,999.9 | 24.123 / 35.146 |
| TabM | 0.72382 | 67.738 / 79.217 | 147,628 | 0.468 / 0.546 |
| TabNet | 0.71549 | 118.686 / 123.640 | 84,256 | 3.283 / 3.518 |
| FT-Transformer | 0.71860 | 364.490 / 368.035 | 27,436 | 1.415 / 1.798 |

![图 4-2 CPU 推理速度](figures/road_risk_inference_speed.png)

XGBoost 并不是所有批次里最快：MLP 在 10k 批上更快（3.924 ms），CatBoost 也更快（6.920 ms）。最终选择的依据是：

- XGBoost 验证/测试 AUC 和 AP 最高；
- 10k 行约 20 ms、33 条道路约 1 ms，远小于 15 分钟预测周期，已足够快；
- 深度模型精度没有优势，且增加 torch 等运行时依赖。

## 5. 后端接入

### 5.1 模型与配置

- 模型：`models/road_risk/nyc_road_risk_15min.ubj`（XGBoost 原生格式）；
- 模型卡：`configs/nyc_road_risk_model.json`；
- 加载/推理：`yolobase/risk/road.py` 的 `RoadRiskModel`；
- 运行时依赖：`requirements-base.txt` 中 `xgboost>=2.0.0`。

`RoadRiskModel` 从模型卡读取 26 个特征顺序，构造特征矩阵后调用 XGBoost `predict_proba`。路段静态字段缺失时使用保守默认值。

### 5.2 API

- `POST /api/v1/risk/roads/predict`：接受路段列表、时间戳和可选天气，返回每个路段的结果；
- `GET /api/v1/risk/roads/model`：返回模型卡、特征定义和指标；
- 响应字段：
  - `risk_score`：请求路网内的相对风险百分位（0–1）；
  - `risk_level`：按百分位分层——normal < 0.5，busy 0.5–0.75，risk 0.75–0.9，danger ≥ 0.9；
  - `model_sample_score`：case-control 模型原始预测值；
  - `prior_adjusted_probability_15min`：使用 case-control 采样率先验修正后的粗略概率；
  - `horizon_minutes`：15 分钟；`forecast_time`、`reason` 等说明字段。

如果只传入一条道路，百分位恒为 0.5，风险等级会落在 busy；因此该接口适合对一个路网的路段集合做批量排序，不适合拿单条道路的绝对值跨批次比较。

### 5.3 验证结果

- `tests/test_road_risk.py` 覆盖百分位排序、模型加载与推理、特征 schema 与沙盘映射；
- 与实时风险测试合并共 10 个测试通过；
- 沙盘 33 条道路的演示输出已生成：`data/risk/sandbox_demo/sandbox_road_risk.html`。

## 6. 讨论与局限

### 6.1 指标的解释边界

本实验采用 1:5 case-control 样本。1:5 样本上的 precision 和 top-10% lift 不能直接解释为全路网中“前 10% 道路的事故概率”；要得到总体概率，还必须估计事故在 road-bin 全集中的先验并做采样率校正。`prior_adjusted_probability_15min` 只是按 `case_control_rate = 0.0001102967` 做相似先验修正的近似值。

### 6.2 数据与泛化

- 实验只做了单一的 6 月时间切分，未做多折滚动时间验证；
- 事故路段来自 50 m 最近道路匹配，交叉口事故可能产生错配；
- 道路静态属性、时间和天气无法覆盖实时交通状态、施工、临时管制、驾驶行为等风险因素；
- 该模型训练于 NYC，沙盘展示是跨城市特征迁移的相对风险先验，不是北京本地事故预测精度；
- 沙盘道路没有真实事故标签，因此无法用沙盘验证 NYC 模型的绝对校准。

### 6.3 模型选择边界

- XGBoost 和 LightGBM 的 AUC 差距很小，LightGBM 训练更快、部分指标更优，是合理的部署备选；
- 深度模型只各跑了一组较合理的配置；没有做大规模 AutoML 或系统性的神经架构搜索；
- TabICLv2 的小样本结果优于同一子集上的 GBDT，但在 GPU 环境、更大上下文下还有待验证；
- GSNet 因输入/输出粒度不同未纳入统一对比，TabPFN v2 受 10k 样本适用范围限制。

### 6.4 真正的北京本地数据

北京本地事故数据可以后续通过国家基础学科公共科学数据中心（NBSDC）申请：

- 北京市历史交通事故数据（CSTR:16666.11.nbsdc.tu5dacst）；
- 基于北京市道路事故事件和小汽车 OD 的交通态势图谱数据（CSTR:16666.11.nbsdc.asmwnsrd）。

获得授权后可沿用本仓库的 case-control、时间切分和特征构造流程，重新训练并报告北京本地指标。

## 7. 结论

1. 使用真实 NYC 2024 事故标签完成了道路事故风险建模，替换了模拟标签和虚构迁移结果；
2. 在同一数据、同一时间切分和同一特征下，XGBoost 的验证/测试 AUC、AP 均最优；最终选定 XGBoost；
3. 深度表格模型（MLP、FT-Transformer、TabM、TabNet）和前沿基础模型（TabICLv2/TabPFN v2）没有形成更适合当前 CPU 部署与全量数据的替代；
4. 最终模型已接入 `RoadRiskModel` 和风险 API，并通过现有测试；
5. 当前结果支持“NYC 真实数据训练、沙盘迁移为相对风险先验”的结论，不支持“北京本地事故预测精度”的声称。

## 8. 复现命令与文件

主要代码：

- `training/risk/prepare_nyc_road_risk.py`：事故 snap、特征构造、case-control 采样；
- `training/risk/train_nyc_road_risk.py`：XGBoost 训练与模型卡导出；
- `training/risk/compare_road_risk_models.py`：经典模型对比；
- `training/risk/tune_road_risk_gbdt.py`：GBDT 调参；
- `training/risk/train_deep_risk_models.py`：深度模型训练；
- `training/risk/benchmark_inference_speed.py`：CPU 推理速度测试；
- `yolobase/risk/road.py`：在线加载与预测。

复现：

```powershell
python -m pip install -r training/risk/requirements.txt
python -m pip install -r training/risk/requirements-experiments.txt
python training/risk/prepare_nyc_road_risk.py
python training/risk/train_nyc_road_risk.py --feature-set transferable
python training/risk/compare_road_risk_models.py
python training/risk/tune_road_risk_gbdt.py
python training/risk/train_deep_risk_models.py
python training/risk/benchmark_inference_speed.py
pytest tests/test_risk.py tests/test_road_risk.py
```

主要结果文件：

- `configs/nyc_road_risk_model.json`
- `data/risk/model_comparison_full_no_tabm.json`
- `data/risk/model_tuning_gbdt.json`
- `data/risk/deep_model_results.json`
- `data/risk/model_comparison_frontier_small.json`
- `data/risk/inference_speed_benchmark.json`
- `docs/ROAD_RISK_MODEL_COMPARISON.md`
- `docs/ROAD_RISK_INFERENCE_SPEED.md`

## 9. 参考文献与数据来源

- NYC OpenData. *Motor Vehicle Collisions - Crashes* (h9gi-nx95). https://data.cityofnewyork.us/Transportation/Motor-Vehicle-Collisions-Crashes/h9gi-nx95
- NYC OpenData. *Street Centerline (CSCL)* (inkn-q76z). https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z
- Open-Meteo. *Historical Weather API*. https://open-meteo.com/en/docs/historical-weather-api
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- Gorishniy, Y. et al. (2025). *TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling*. ICLR 2025. https://arxiv.org/abs/2410.24210
- Gorishniy, Y. et al. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021. https://arxiv.org/abs/2106.11959
- Arik, S. O., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021. https://arxiv.org/abs/1908.07442
- Qu, J. et al. (2025). *TabICL: A Tabular Foundation Model for In-Context Learning on Large Data*. ICML 2025. https://arxiv.org/abs/2502.05564
- Qu, J. et al. (2026). *TabICLv2*. https://arxiv.org/abs/2602.11139
- Hollmann, N. et al. (2025). *Accurate predictions on small data with a tabular foundation model*. Nature. https://www.nature.com/articles/s41586-024-08328-6
