# 风险模块真实数据与复现说明

这里提供两条相互独立的真实数据风险链路，替代原 SummerProject2026 中“占位 LSTM + 模拟标签 CatBoost/GSNet 北京迁移”的方案。

## 1. 实时道路风险评估（无训练标签也可运行）

实现：`yolobase/risk/`

- 从跟踪器的 `velocity_mps`、`preceding_id`、`space_headway_m` 计算每辆车的 `TTC` 与 `DRAC`：
  - `TTC = space_headway / Δv`
  - `DRAC = Δv² / (2 × space_headway)`
  - 当 `TTC < 3 s` 且 `DRAC > 3.4 m/s²` 时记为一对危险跟驰冲突。
- 在 15 s 滑窗内统计**不同 (follower, leader) 冲突对数** N，输出
  `risk = 1 - exp(-N / scale)`，其中 `scale` 由真实 NGSIM 轨迹标定。
- 校准文件：`configs/realtime_risk_calibration.json`
  - 输入：NGSIM US-101 三个 15 分钟片段（0750-0805、0805-0820、0820-0835），每个 1,048,575 行。
  - 前两个片段用于标定，最后一个留作检验：校准 q99=9，`scale = 9 / ln(4) = 6.492`；检验片段 q95=6、q99=10。
  - 质量守恒和单位换算在 `calibrate_ngsim.py` 中完成，NGSIM 的 `v_Vel` 为 ft/s、`Space_Headway` 为 ft，统一换算为 SI。
- **风险分数不是事故概率**，是替代安全指标（SSM）冲突指数；正常无冲突时输出 0，这是有意设计。

### 校准复现

```powershell
python -m pip install -r training/risk/requirements.txt
python training/risk/download_ngsim_us101.py
python training/risk/calibrate_ngsim.py `
  --input data/risk/raw/0750_0805_us101_smoothed_11_.zip `
          data/risk/raw/0805_0820_us101_smoothed_11_.zip `
          data/risk/raw/0820_0835_us101_smoothed_11_.zip `
  --output configs/realtime_risk_calibration.json
```

NGSIM 原始数据来源：U.S. DOT FHWA NGSIM Vehicle Trajectories and Supporting Data
（数据集 ID `8ect-6jqj`，DOI [10.21949/1504477](https://doi.org/10.21949/1504477)）。
本仓库直接使用的是公开的 Savitzky-Golay window-11 衍生副本
`Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing`；如需完全原始未平滑
数据，可从官方门户下载后替换输入文件重跑，脚本同时兼容原始列名。

流式实现校验：

```powershell
python training/risk/validate_realtime_engine_ngsim.py
```

它把真实轨迹逐帧送入 `RealtimeRiskEngine`，与离线按同一 15 s/5 s 定义统计的冲突
对数比较；本次前 300 s 的 58/58 个窗口完全一致。

## 2. 道路事故风险预测（真实事故标签）

实现：`yolobase/risk/road.py`

任务：对每条路段，在 15 分钟特征 bin 预测**下一个 15 分钟 bin 是否至少发生 1 起可
报告事故**。模型输入只使用路段静态属性和当前时间/天气，不使用未来信息。

真实数据：

- NYC OpenData Centerline（CSCL，resource `inkn-q76z`）：122,360 条中心线，过滤出
  110,514 条可通行机动车路段。使用字段包括路段长度、车道数、限速、道路类型、
  单行方向、端点节点度等。
- NYC OpenData Motor Vehicle Collisions（`h9gi-nx95`），2024-01-01 至 2024-06-30，
  坐标有效事故 42,849 起；取 50 m 内最近路段，得到 42,684 条可用事故记录
  （42,680 条进入 15 分钟预测样本）、42,591 个正类 road-bin。
- Open-Meteo 逐小时历史天气（纽约，2024 Jan-Jun）。

建模：

- case-control：保留全部正类 road-bin，每个正类随机采样 5 个同一时期无事故的负类
  road-bin，总计 255,546 行（train 164,586 / val 46,128 / test 44,832）。
- 时间切分：特征时间 1-4 月为训练、5 月为验证、6 月为测试。
- XGBoost 二分类模型（调参后），26 个特征；初版 CatBoost 已通过对比实验评估并
  被替换为当前部署的 XGBoost。数据准备脚本会把 CRS 投影、道路节点度、
  最近路段关联和 case-control 采样结果写入 `data/risk/processed/`。
- 测试集（1:5 case-control）：
  - AUC = **0.74207**
  - average precision = **0.36762**
  - top-10% precision = **0.43889**，相对 base rate 的 lift = **2.633**
  - 同特征 logistic 基线 AUC = **0.67650**
  - 这些指标是在 case-control 样本上计算的，**不能当成全路段总体事故概率**。
- 模型文件：`models/road_risk/nyc_road_risk_15min.ubj`
- 模型卡：`configs/nyc_road_risk_model.json`

模型对比实验（CatBoost/XGBoost/LightGBM/随机森林/Logistic/TabM/TabICL 等）及其
选择依据见 [docs/ROAD_RISK_MODEL_COMPARISON.md](../../docs/ROAD_RISK_MODEL_COMPARISON.md)。
本轮补充训练的深度模型（MLP、FTTransformer、TabM、TabNet）和 CPU 推理速度表见
[docs/ROAD_RISK_INFERENCE_SPEED.md](../../docs/ROAD_RISK_INFERENCE_SPEED.md)；
最终选定 XGBoost。

复现：

```powershell
python training/risk/download_nyc_centerline.py
python training/risk/download_nyc_reference_data.py
python training/risk/prepare_nyc_road_risk.py
python training/risk/train_nyc_road_risk.py --feature-set transferable
```

如果需要重跑对比/调参实验：

```powershell
python -m pip install -r training/risk/requirements-experiments.txt
python training/risk/compare_road_risk_models.py
python training/risk/tune_road_risk_gbdt.py
python training/risk/compare_frontier_models.py
python training/risk/train_deep_risk_models.py
python training/risk/benchmark_inference_speed.py
python training/risk/make_realtime_calibration_plot.py
python training/risk/build_experiment_reports.py
```

DOCX 报告由 Markdown 源文件生成；如需重新生成，请先安装
`python -m pip install -r training/risk/requirements-reports.txt`。

数据来源与字段：

- [NYC Centerline](https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z)
- [NYC Motor Vehicle Collisions](https://data.cityofnewyork.us/Transportation/Motor-Vehicle-Collisions-Crashes/h9gi-nx95)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)

### 沙盘道路先验

`training/risk/demo_sandbox_road_risk.py` 会把 TrafficProject-Sandbox 的 33 条道路
映射到模型的特征空间（expressway→highway、bridge→bridge、tunnel→tunnel 等），
并把节点度从路网拓扑中计算出来，输出相对风险排名：

```powershell
python training/risk/demo_sandbox_road_risk.py --timestamp "2026-12-15 08:30:00"
```

产物在 `data/risk/sandbox_demo/`。这是**跨城市、跨域的特征迁移先验**，不是北京
事故概率；沙盘道路没有真实事故标签，因此用它做“相对风险排序 / 冷启动先验”是
可解释的，但不能宣称在北京完成了 GSNet 级数值精度验证。

## 3. 如果要北京本地原因

真正适合北京训练/微调的公开数据是国家基础学科公共科学数据中心的：

1. **北京市历史交通事故数据**（CSTR:16666.11.nbsdc.tu5dacst，2015 年，6.79 MB，
   完全共享）；元数据显示其来自 2015 年北京交警现场勘测记录，覆盖五环、八达岭高速
   测试路段，含轻微/一般事故。
   <https://nbsdc.cn/general/dataDetail?id=61934d5799f1de45b820742d>
2. **基于北京市道路事故事件和小汽车 OD 的交通态势图谱数据**
   （CSTR:16666.11.nbsdc.asmwnsrd，111.8 MB，约 80 万条记录，含事故、拥堵、OD、
   link、经纬度、道路名称、速度等）。
   <https://nbsdc.cn/general/dataDetail?id=63159e3b99f1de693a69d25e&type=1>

这两个数据集需要在 NBSDC 注册登录、加入购物车/提交数据申请，审批通过后获得下载
链接；站点公开 API 只提供元数据，文件下载接口未登录时会返回 403。拿到文件后，
按本目录的 `prepare_nyc_road_risk.py` 结构改写为北京道路/事故字段即可复用同一
训练与评估逻辑，届时应重新报告北京本地的时间切分指标。

注意：我们没有把 NBSDC 数据冒充为已使用数据。当前交付的模型明确是 NYC 2024 真实
标注上训练、通过可迁移道路特征迁移到沙盘道路的相对风险模型。
