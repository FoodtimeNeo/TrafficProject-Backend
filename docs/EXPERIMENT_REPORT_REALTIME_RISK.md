# 实验报告一：基于 TTC/DRAC 的实时道路冲突风险评估

**项目：** TrafficProject-Backend 风险模块
**报告日期：** 2026-12-17
**版本：** v1.0
**方案定位：** 以可解释的替代安全指标（SSM）替代不可追溯的 LSTM 实时风险预测

## 摘要

本方案不再训练一个缺少事故标签的“风险概率”神经网络，而是直接使用车辆跟踪器输出的车速、前车关系和车头间距，按替代安全指标 TTC/DRAC 识别跟驰冲突，并在 15 s 滑窗内统计不同冲突对的数量。通过真实 NGSIM US-101 轨迹标定风险映射尺度，得到 0–1 的冲突风险指数。

实验结果表明：在 330 个 NGSIM 标定窗口上，窗口冲突数 q99 为 9，对应风险 0.75，求得 `scale = 9 / ln(4) = 6.492128`；在独立留出的 141 个窗口上，冲突数 q95 为 6、q99 为 10，风险指数最大值为 0.8163。把真实 NGSIM 轨迹逐帧送入流式引擎后，前 300 s 的 58 个检查窗口与离线统计全部一致（58/58）。

该风险指数是相对冲突风险指标，不是事故概率。它的优势是无需事故标签、每一步都能追溯到公式和真实轨迹、没有冲突时严格输出 0。最终方案已作为 `RiskAssessmentPlugin` 默认接入 `YoloPipeline`，并暴露实时风险 API 与 WebSocket 字段。

## 1. 背景与目标

### 1.1 原实现的问题

旧 SummerProject2026 的实时风险模块使用 LSTM，但存在以下不可复核的问题：

- `app/modules/lstm/scaler_params.json` 自身标注了 `_note`，要求运行 notebook 导出真实训练统计并替换当前手填的占位均值/方差；
- 仓库中没有可复现的 NGSIM 训练脚本、真实 scaler 导出或训练日志；
- 旧特征提取器中的 `risk_flag` 只检查 TTC 阈值，和答辩口径中的“TTC<3 s 且 DRAC>3.4 m/s²”不一致；
- 因此旧模型输出的风险数值无法说明来自什么数据、按什么标准训练。

### 1.2 实验目标

本方案要回答三个问题：

1. 能否不依赖事故标签，仅以真实车辆运动学构造可解释的实时风险指数？
2. 该指数能否用真实轨迹数据完成标定，并在留出数据上保持合理分布？
3. 该算法能否接入现有视频检测/跟踪流水线，并在流式场景下复现离线统计？

本报告只评价“冲突风险指数”的构造与工程可复现性，不声称完成了事故概率预测。

## 2. 方法

### 2.1 输入与运动学公式

对每一帧，跟踪器提供每辆车的：

- `track_id`、`class_name` 等基础标识；
- `velocity_mps`：车速，单位 m/s；
- `preceding_id`：同车道前车编号；
- `space_headway_m`：与前车的车头间距，单位 m；
- 轨迹出现时长，用于剔除单帧不稳定检测。

对同车道“后车—前车”对，设：

- 后车速度 `v_f`，前车速度 `v_l`，车头间距 `h`；
- 相对接近速度 `Δv = v_f - v_l`。

定义：

```text
TTC  = h / Δv
DRAC = Δv² / (2h)
```

TTC（Time to Collision）表示按当前相对速度还需多久追上；DRAC（Deceleration Rate to Avoid Crash）表示为避免碰撞所需的最小减速度。只有同时满足 `TTC < 3 s` 和 `DRAC > 3.4 m/s²` 时，才将这一对车记为一次危险跟驰冲突。

### 2.2 有效冲突条件

为避免把无效目标或噪声当成风险，冲突判定还要求：

| 条件 | 取值 |
|---|---:|
| 最小接近速度 | 0.5 m/s |
| 有效车头间距范围 | 0.5–500 m |
| 车身/轨迹最小成熟时间 | 0.2 s |
| 冲突阈值 | TTC < 3 s 且 DRAC > 3.4 m/s² |

如果两车不接近、没有有效间距、前车缺失，或车辆轨迹尚未稳定，则不计入危险对。

### 2.3 滑窗与冲突计数

同一对车在连续多帧中可能持续处于危险状态，因此不能按帧重复计数。流式引擎为每个 `(stream_id, follower, leader)` 维护冲突记录，记录第一次危险时刻、最后一次危险时刻、最小 TTC/最大 DRAC 及样本数：

- 统计窗口长度：15 s；
- 历史采样步长：5 s，与 NGSIM 标定一致；
- 窗口内冲突数 `N`：当前时刻仍在 15 s 内出现过的**不同冲突对数量**；
- 超过窗口加上 1 s 缓冲的旧冲突记录会被清理；
- 风险分：

```text
risk = 1 - exp(-N / scale)
```

当没有冲突时 `N=0`，风险严格为 0。该映射是一个有界饱和函数，随着冲突对数量增加而趋于 1，用来表达“短时冲突暴露强度”，不是事故概率。

### 2.4 风险等级

当前等级阈值如下：

| 等级 | 风险区间 |
|---|---:|
| normal | `risk <= 0.25` |
| busy | `0.25 < risk <= 0.50` |
| risk | `0.50 < risk <= 0.75` |
| danger | `risk > 0.75` |

### 2.5 为什么选择 TTC/DRAC 而不是继续训练 LSTM

1. **无事故标签仍能运行**：TTC/DRAC 只需要跟踪器的运动学字段；
2. **可直接解释**：每一个风险分都能追溯到某一窗口内的具体冲突对和最小 TTC/最大 DRAC；
3. **可失败但不造假**：没有冲突时输出 0，不通过未经验证的权重制造风险分数；
4. **可和真实数据对齐**：NGSIM US-101 有真实车辆轨迹和 `Preceding`/`Space_Headway` 字段，可用于标定分布尺度。

## 3. 数据与标定设计

### 3.1 数据来源

使用 U.S. DOT/FHWA NGSIM US-101 车辆轨迹数据（数据集 ID `8ect-6jqj`，DOI [10.21949/1504477](https://doi.org/10.21949/1504477)），采用公开的 Savitzky-Golay window-11 平滑衍生版本。三个连续 15 分钟片段如下：

| 片段 | 行数 | 车辆数 | 帧数 | 片段时长 (s) | 窗口数 |
|---|---:|---:|---:|---:|---:|
| 0750–0805 | 1,048,575 | 1,993 | 8,899 | 889.8 | 175 |
| 0805–0820 | 1,048,575 | 1,533 | 7,887 | 788.6 | 155 |
| 0820–0835 | 1,048,575 | 1,298 | 7,180 | 717.9 | 141 |

数据字段使用 `Vehicle_ID`、`Frame_ID`、`Global_Time`、`v_Vel`、`Preceding`、`Space_Headway` 等。脚本把 NGSIM 原始单位统一换算成 SI：

- `v_Vel`：ft/s → m/s（乘 0.3048）；
- `Space_Headway`：ft → m（乘 0.3048）；
- `Global_Time` 统一为毫秒。

前两个片段用于标定（合计 330 个窗口），第三个片段留作验证（141 个窗口）。

### 3.2 标定方法

标定只估计一个一维尺度参数 `scale`。按下列规则映射：

```text
risk = 1 - exp(-N / scale)
q99(risk_calibration) = 0.75
```

因此：

```text
scale = q99(N) / ln(1 / (1 - 0.75))
      = 9 / ln(4)
      = 6.492128
```

标定片段 330 个窗口的冲突数分布为：p50 = 0、p95 = 6、p99 = 9。由此确定的 `scale = 6.492128` 被写入 `configs/realtime_risk_calibration.json`。

### 3.3 评价指标

本实验不计算 AUC/分类准确率，因为 NGSIM 没有“事故/未事故”标签。本实验检查：

- 标定片段和留出验证片段的冲突数分布；
- 标定后风险分布与阈值覆盖；
- 流式引擎与离线冲突统计的一致性；
- 单元测试和端到端流水线烟测。

## 4. 实验结果

### 4.1 NGSIM 窗口统计

| 片段 | 用途 | 危险帧行数 | 冲突片段数 | 冲突数均值 | p95 | p99 | 最大冲突数 | 风险 p95 | 风险 p99 | 风险最大值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0750–0805 | 标定 | 341 | 72 | 1.2229 | 5.3 | 10.0 | 13 | 0.5569 | 0.7857 | 0.8650 |
| 0805–0820 | 标定 | 486 | 61 | 1.2516 | 6.0 | 8.0 | 9 | 0.6031 | 0.7084 | 0.7500 |
| 0820–0835 | 留出验证 | 361 | 62 | 1.3546 | 6.0 | 10.0 | 11 | 0.6031 | 0.7857 | 0.8163 |

标定片段合并后 q99=9，验证片段 q99=10；验证片段的风险 p95 为 0.6031，q99 为 0.7857，最大 0.8163，说明标定得到的尺度在时间上相邻但未参与标定的片段上保持了相近的数量级。

![图 4-1 NGSIM 冲突数分布与风险映射标定](figures/realtime_risk_calibration.png)

### 4.2 风险映射示例

按 `scale = 6.492128`：

| 冲突对数 N | 风险分 | 风险等级 |
|---:|---:|---|
| 0 | 0.0000 | normal |
| 1 | 0.1428 | normal |
| 2 | 0.2651 | busy |
| 3 | 0.3700 | busy |
| 4 | 0.4604 | busy |
| 5 | 0.5371 | risk |
| 6 | 0.6031 | risk |
| 7 | 0.6598 | risk |
| 8 | 0.7084 | risk |
| 9 | 0.7500 | risk |
| 10 | 0.7857 | danger |

### 4.3 流式引擎与离线一致性

把 NGSIM `0750_0805` 前 300 s 的真实轨迹逐帧送入 `RealtimeRiskEngine`，每 5 s 与离线按同一 15 s 窗口定义统计的不同冲突对数比较：

- 比较窗口数：58；
- 完全一致的窗口数：58；
- 最大差异：0。

结果保存在 `data/risk/ngsim_engine_validation.json`。该验证说明流式实现对冲突对的去重、窗口边界和过期逻辑与离线标定脚本一致，而不只是“代码能跑”。

### 4.4 单元测试与端到端烟测

- `tests/test_risk.py` 共 6 个测试，覆盖 TTC/DRAC 公式、非接近对处理、风险映射与等级、持续冲突只计一次并在过期后归零、轨迹成熟度过滤、标定文件和 pipeline 插件更新。
- 与道路风险模块测试合并运行：`10 passed`。
- 端到端烟测曾用两路合成视频（无冲突流和有冲突流）跑通 YOLO→跟踪→风险插件；有冲突流随 4/6/8 个冲突对输出约 0.46/0.60/0.71，无冲突流输出 0，与 `1-exp(-N/6.492)` 一致。

## 5. 后端接入

### 5.1 模块结构

- `yolobase/risk/core.py`：TTC/DRAC 公式、冲突判定、风险映射、等级与配置加载；
- `yolobase/risk/engine.py`：按 stream 维护轨迹和冲突滑窗，输出实时快照；
- `yolobase/risk/plugin.py`：实现 `RiskAssessmentPlugin`；
- `configs/realtime_risk_calibration.json`：NGSIM 标定结果和全部阈值。

### 5.2 流水线接入

`YoloPipeline` 的默认插件列表同时挂载 `TrafficAnalyticsPlugin` 和 `RiskAssessmentPlugin`。插件有两点工程约束：

- 风险计算按 `sample_interval_s = 0.1`（10 Hz）节流，避免在 30+ FPS 的视频推理热路径上每个目标每帧重复计算；
- 每个 `stream_id` 独立维护状态；停止推理或超时后快照标记 `stale`。

### 5.3 API 与 WebSocket

- `GET /api/v1/streams/{stream_id}/risk`：单路实时风险快照；
- `GET /api/v1/risks`：返回所有 stream 的风险和全局参考信息；
- `GET /api/v1/risks/reference`：返回阈值、窗口参数、版本与标定来源；
- WebSocket `/ws/telemetry`：在 telemetry 消息中携带 `risks` 字段。

风险快照包含 `risk_score`、`risk_level`、`conflict_count`、`min_ttc_s`、`max_drac_mps2`、`window_sec`、`step_sec`、`calibration_version`、`source`、`definition`，以及当前窗口内最多 8 个冲突对的明细。

## 6. 讨论与局限

### 6.1 风险分的含义

`risk_score` 是由替代安全指标构造的**相对冲突风险指数**。它能在两类车辆发生跟驰冲突时给出可解释的高分，但不能解释为“未来 N 分钟内发生事故的概率”。

### 6.2 方法的局限

1. **覆盖范围有限**：当前只使用同车道 `preceding_id` 跟驰冲突，不包含交叉口冲突、变道横向冲突、行人/非机动车冲突。
2. **依赖跟踪质量**：`preceding_id`、`space_headway_m`、车速的稳定性直接决定结果；检测抖振和小目标漏检会带来个别虚假冲突。
3. **标定来源单一**：`scale` 由 US-101 高速公路轨迹标定，不能保证适用于城市路口、隧道、不同摄像机和不同跟踪器。
4. **阈值来自通用 SSM 设计**：`TTC<3 s` 与 `DRAC>3.4 m/s²` 是可解释的工程阈值，不是本项目重新学习得到的最优阈值。
5. **没有事故级标签**：NGSIM 没有真实事故标签，因此本实验验证的是方法可运行性和标定分布，不是事故预测精度。

### 6.3 工程风险

- 在部署新相机或改跟踪器后应重新检查冲突分布；
- 风险等级阈值可以根据交通管理需求调整，但不应与事故概率混用；
- 如果把该指数展示给前端，应明确使用“冲突风险指数”而不是“事故概率”。

## 7. 结论

本方案已完成从真实轨迹标定、流式引擎、pipeline 插件到 API 的后端接入：

- NGSIM 标定得到 `scale = 6.492128`，q99=9 对应风险 0.75；
- 留出片段上风险分布与标定片段接近；
- 流式统计与离线统计在 58 个检查窗口上完全一致；
- 无冲突时严格输出 0，风险与具体冲突对明细可追溯；
- 当前方案没有训练事故概率模型，不虚构 LSTM 权重。

对本任务而言，TTC/DRAC 冲突风险指数比不可追溯的 LSTM 更适合作为可解释的实时风险预警信号；真正的“事故概率”仍需在具备本地事故标签和经校准的暴露量/跟踪数据后另行建模。

## 8. 复现与产物

主要文件：

- `configs/realtime_risk_calibration.json`
- `data/risk/ngsim_engine_validation.json`
- `data/risk/ngsim_risk_windows.csv`
- `yolobase/risk/core.py`、`engine.py`、`plugin.py`
- `training/risk/calibrate_ngsim.py`、`validate_realtime_engine_ngsim.py`
- `tests/test_risk.py`

复现命令：

```powershell
python -m pip install -r training/risk/requirements.txt
python training/risk/download_ngsim_us101.py
python training/risk/calibrate_ngsim.py `
  --input data/risk/raw/0750_0805_us101_smoothed_11_.zip `
          data/risk/raw/0805_0820_us101_smoothed_11_.zip `
          data/risk/raw/0820_0835_us101_smoothed_11_.zip `
  --output configs/realtime_risk_calibration.json
python training/risk/validate_realtime_engine_ngsim.py
python training/risk/make_realtime_calibration_plot.py
pytest tests/test_risk.py tests/test_road_risk.py
```

## 9. 参考与数据来源

- U.S. Department of Transportation / FHWA. *Next Generation Simulation (NGSIM): US-101 Vehicle Trajectories*. Dataset ID `8ect-6jqj`; DOI [10.21949/1504477](https://doi.org/10.21949/1504477).
- NGSIM US-101 smoothed trajectory mirror: [Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing](https://github.com/Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing).
- 项目内方法说明与审计：[docs/RISK_REPLACEMENT.md](RISK_REPLACEMENT.md).
- Hayward, J. C. (1972). *Near-miss determination through use of a scale of danger*. Highway Research Record, 384, 24–34.（TTC 概念来源）
