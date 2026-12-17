# 道路事故风险模型推理速度与最终选型

## 结论

**最终选定 XGBoost。**

本轮在同一台 CPU 机器上补测了 MLP、FT-Transformer、TabM、TabNet 四类深度表格模型，并把 GBDT/线性基线一并纳入推理速度表。结果说明：

- XGBoost 不是所有批次里最快的模型，但它的验证 AUC、测试 AUC 和测试 AP 最高；
- XGBoost 在 10,000 行批次上约 20 ms，在 33 条道路的小请求上约 1 ms，远低于 15 分钟风险预测周期，推理速度不是瓶颈；
- 四类深度表格模型的测试 AUC 都低于 XGBoost；
- 更快的 MLP、Logistic、CatBoost 等没有带来更高的风险排序质量；TabICLv2 在 10k 小样本子集上最强，但 CPU 推理成本过高。

## 1. 测量设置

- 硬件：AMD Ryzen 9 7945HX，32 逻辑线程；CPU-only，固定 8 个线程。
- 软件：xgboost 3.4.1、lightgbm 4.7.0、catboost 1.2.10、torch 2.13.0+cpu、pytorch-tabnet 4.1.0。
- 大测试批：从 6 月测试集随机抽 10,000 行；先 warm-up 2 次，再计时 5 次，取中位数和 p95。
- 小测试批：随机抽 33 行，模拟沙盘路网规模；先 warm-up 5 次，再计时 30 次，取中位数和 p95。
- 计时范围：模型预测调用本身（包括 PyTorch 模型的 scaler、tensor 转换；不包括 HTTP、JSON 序列化、道路特征构造、模型加载）。
- 对 GBDT 设置 `n_jobs=8` / `thread_count=8`；PyTorch 设置 `torch.set_num_threads(8)`。

## 2. 推理速度表

![CPU inference speed](figures/road_risk_inference_speed.png)

按 10,000 行批次中位延迟从低到高排序：

| 模型 | Test AUC | 10k 批延迟 ms（中位 / p95） | 10k 吞吐（行/s） | 33 行延迟 ms（中位 / p95） |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.67650 | 1.858 / 2.334 | 5,382,131.3 | 0.123 / 0.166 |
| MLP | 0.72024 | 3.924 / 3.989 | 2,548,484.9 | 0.227 / 0.241 |
| CatBoost | 0.73837 | 6.920 / 8.014 | 1,445,024.1 | 0.576 / 0.621 |
| **XGBoost（部署模型）** | **0.74207** | 20.136 / 20.353 | 496,630.4 | 1.009 / 1.094 |
| LightGBM | 0.74119 | 34.764 / 34.884 | 287,649.8 | 0.440 / 0.461 |
| HistGradientBoosting | 0.73844 | 51.904 / 53.696 | 192,663.0 | 3.377 / 4.404 |
| RandomForest | 0.73270 | 56.180 / 56.426 | 177,999.9 | 24.123 / 35.146 |
| TabM | 0.72382 | 67.738 / 79.217 | 147,627.8 | 0.468 / 0.546 |
| TabNet | 0.71549 | 118.686 / 123.640 | 84,255.7 | 3.283 / 3.518 |
| FTTransformer | 0.71860 | 364.490 / 368.035 | 27,435.6 | 1.415 / 1.798 |

说明：

- 表中 Test AUC 来自前面的模型训练/对比实验；XGBoost 的 AUC 是 1–4 月模型在 6 月的留出指标，**部署 artifact 用 1–6 月全量数据重训，不用其在 6 月上的 in-sample 输出做评估**。
- benchmark 中 CatBoost 重新训练后的测试 AUC 为 0.73777，与调参实验的 0.73837 有很小差异，来自训练流程/早停的细微差异，不影响比较结论。
- 深度模型的推理耗时差异明显：MLP 很快但精度仍低于 XGBoost，FTTransformer/TabNet 则明显更慢；XGBoost 在 10k 批上不是最快，但 33 行请求约 1 ms，对于每 15 分钟一次的道路风险预测已经足够。

## 3. 深度模型结果

全量 26 特征、同一时间切分下：

| 深度模型 | Val AUC | Test AUC | Test AP | 说明 |
|---|---:|---:|---:|---|
| TabM | 0.72725 | 0.72382 | 0.34304 | k=16, 2 blocks, d=128 |
| MLP | 0.72361 | 0.72024 | 0.33976 | 3 层 MLP，早停 |
| FTTransformer | 0.72035 | 0.71860 | 0.33688 | 2 层 Transformer encoder |
| TabNet | 0.71565 | 0.71549 | 0.33086 | n_d=n_a=16, n_steps=3 |

四类深度模型都没有超过 XGBoost（Test AUC 0.74207）。TabICLv2 作为表格基础模型，10k 训练上下文 + 8 个 estimators 在 2,000 行上需要约 **79.98 秒** CPU 推理，远高于上表，也不适合当前服务部署。

## 4. 最终选择

选择 XGBoost 的理由：

1. **精度最高**：验证 AUC 0.74575，6 月测试 AUC 0.74207、AP 0.36762，是完整数据实验中最高的一组。
2. **速度足够**：10,000 行约 20 ms，33 条道路约 1 ms，远小于 15 分钟预测周期。
3. **部署简单**：原生 `.ubj` 单文件，CPU 推理，无需 torch/tabnet/tabicl 等深度学习运行时。
4. **表现稳定**：同一个模型家族在 GBDT 调参实验中验证结果最好；LightGBM 非常接近，是备选。

## 5. 复现与产物

```powershell
python training/risk/train_deep_risk_models.py
python training/risk/benchmark_inference_speed.py
python training/risk/make_inference_speed_plot.py
```

- 推理结果：`data/risk/inference_speed_benchmark.json`
- 深度模型结果：`data/risk/deep_model_results.json`
- 深度模型脚本：`training/risk/train_deep_risk_models.py`、`training/risk/deep_tabular_models.py`
- 精度与前沿模型对比：[ROAD_RISK_MODEL_COMPARISON.md](ROAD_RISK_MODEL_COMPARISON.md)
- 最终生产模型：`models/road_risk/nyc_road_risk_15min.ubj`
- 生产模型卡：`configs/nyc_road_risk_model.json`

局限：推理速度是单机 CPU、固定 8 线程、固定批次的结果；GPU 或不同线程数会改变深度模型与 GBDT 的相对耗时，但不会改变本任务上 XGBoost 的精度优势。
