# 道路风险模块替换方案与审计记录

本文对应原 SummerProject2026 答辩/工程里的两条风险线，并在 TrafficProject-Backend
中给出了可运行、可复现的真实数据替代实现。核心原则只有一条：**只报告能从代码和
数据重新算出来的结果；无法验证的北京迁移结果全部删除。**

## 1. 原实现审计：哪里是假的

### 1.1 实时风险评估（原 LSTM）

- `SummerProject2026-Backend/app/modules/lstm/scaler_params.json` 的 `_note` 明确写着
  “Replace this file after running notebook Cell export_scaler with actual training
  statistics”，其 mean/scale 是手填占位值；`main.py` 还会直接加载这个文件。
- 仓库中没有可复现的 NGSIM 训练脚本、真实 scaler 导出或训练日志；
  `TrafficFeatureExtractor._calculate_micro_metrics` 的 `risk_flag` 只检查了
  `TTC < 3`，与答辩/PPT 宣称的“TTC<3 s 且 DRAC>3.4 m/s²”并不一致。
- 因而旧 LSTM 的风险数值无法追溯，不能作为“已用真实轨迹训练过的模型”继续使用。

### 1.2 道路风险预测（原线上 CatBoost / GSNet 北京迁移）

- `traffic_predict/data/processed/compact_risk_dataset_simulated.csv` 文件名即
  `simulated`，200,000 行、316 个 0.01° 网格、2024-01 数据。其 `risk_label` 是
  连续生成的 0–1 值，并没有和同路段、同时段真实事故一一对应；
  `crashes_last_24h` 在单网格内也只有 2–4 个离散取值，不能当作真实历史事故。
  `traffic_predict/models/metrics.json` 中三个树模型对该标签的 R² 只有
  0.02–0.06，这个训练集不能支撑线上“事故风险预测”的可信度。
- `traffic_predict/scripts/run_beijing_road_gsnet_demo.py` 中，道路车流由
  `simulate_traffic()` 用固定随机种子生成；送入 GSNet 的风险通道也是按
  `0.16 + 0.46*congestion + ...` 手算的 `road_risk_seed`，并没有北京事故记录。
  所谓北京迁移消融 `outputs/transfer_ablation_plots/*` 的数据源就是这一套模拟量，
  只能说明“模拟数据上的自洽性”，不能说明“北京事故预测精度”。
- 需要区分：`GSNet/data/nyc/all_data.pkl` 与 `data/chicago/all_data.pkl` 是真实的
  官方 GSNet 数据。本地形状分别为 `(8760, 48, 20, 20)`（NYC 2013 全年逐小时）和
  `(5832, 41, 20, 20)`（Chicago 2016-02 至 2016-09 逐小时），与官方 readme 一致。
  本地 `outputs/full_train_nyc/checkpoints/best_model.pt` 的元数据为 epoch 23、
  test RMSE 7.615、Recall 33.16%、MAP 0.1787；答辩稿里的 7.52/0.342/0.186 和
  北京迁移曲线不应再作为“本项目的北京实验结果”呈现。

## 2. 替代方案

### 2.1 实时风险评估：TTC/DRAC 替代安全指标（SSM）冲突指数

不训练 LSTM，改为直接用跟踪器真实运动学量计算：

```
TTC  = space_headway / max(v_follower - v_leader, 0)
DRAC = (v_follower - v_leader)^2 / (2 * space_headway)
```

- 冲突阈值：`TTC < 3 s` **且** `DRAC > 3.4 m/s²`；只有同车道前车关系
  `preceding_id` 成立时才计入。
- 15 s 滑窗统计“不同跟驰冲突对数” N；风险指数
  `risk = 1 - exp(-N / scale)`，`scale` 由真实 NGSIM 数据标定。
- NGSIM US-101 三个 15 分钟片段（每段 1,048,575 行）参与标定：前两段拟合，
  第三段留出验证；校准 q99=9，`scale=9/ln(4)=6.492`。
- 风险分是 **SSM 冲突指数**，不是事故概率；没有冲突时输出 0，不造假风险。

代码入口：

- `yolobase/risk/core.py`：TTC/DRAC、风险映射、配置
- `yolobase/risk/engine.py`：按 stream 维护轨迹/冲突窗口
- `yolobase/risk/plugin.py`：挂入 `YoloPipeline` 的 `RiskAssessmentPlugin`
- `configs/realtime_risk_calibration.json`：NGSIM 标定结果

接口：

- `GET /api/v1/streams/{stream_id}/risk`
- `GET /api/v1/risks`
- `GET /api/v1/risks/reference`
- WebSocket `/ws/telemetry` 的 `risks` 字段

### 2.2 道路风险预测：真实 NYC 2024 事故标签，15 分钟 case-control 模型

真正替换掉模拟训练集，不再使用 `compact_risk_dataset_simulated.csv`：

- 任务：在 15 分钟特征 bin 预测**下一个 15 分钟**该路段是否至少出现 1 起真实事故。
- 数据：NYC 2024-01-01 至 2024-06-30 有效坐标事故 42,849 条，50 m 内匹配到路段
  42,684 条（进入 15 分钟预测样本 42,680 条）；110,514 条可行驶路段；Open-Meteo
  真实逐小时天气（America/New_York 时区）；Centerline 的车道、限速、道路类型、
  节点度等真实属性。
- 采样：全量正类 + 每个正类 5 个随机负类，时间切分 train 1–4 月、val 5 月、
  test 6 月。
- 模型：调参后的 XGBoost 二分类（26 个可迁移特征；验证 AUC 0.74575）；测试集
  AUC 0.74207、AP 0.36762、top-10% lift 2.633；同特征 logistic 基线 AUC 0.67650。
  初版 CatBoost 已按对比实验切换为 XGBoost，完整对比见
  [ROAD_RISK_MODEL_COMPARISON.md](ROAD_RISK_MODEL_COMPARISON.md)。测试阶段 1:5 case-control
  指标不能直接当全路段总体概率报告，模型卡 `configs/nyc_road_risk_model.json`
  已写明这一点。
- 模型文件：`models/road_risk/nyc_road_risk_15min.ubj`。
- 在线输出：`risk_score` 是**该请求道路网络内的相对风险百分位**；`risk_level`
  按百分位分层；`prior_adjusted_probability_15min` 是用 case-control 采样率做先验
  修正的粗略概率估计。前端如果显示百分比，必须显示成“相对风险指数”而不是
  “事故概率”。
- 对沙盘：用 33 条道路的静态属性 + 节点度 + 当前时间/天气，走同一套特征 schema，
  输出相对排序（`training/risk/demo_sandbox_road_risk.py`）。这是**跨城市特征迁移
  先验**，不伪称北京事故概率。

> 如果直接复用 SummerProject2026 旧前端：其 `predictionRiskToText` 仍按旧分数
> 0.3/0.5 切分。新接口的 `risk_score` 是网络内百分位，若沿用旧阈值会把约一半道路
> 标成“危险”。前端应改为直接使用新接口返回的 `risk_level`，或把阈值改为
> 0.5/0.75/0.9。

接口：

- `POST /api/v1/risk/roads/predict`
- `GET /api/v1/risk/roads/model`

示例（省略其余道路；`weather` 不传时用保守默认值，`fetch_weather=true` 时按
首个带经纬度的路段抓取 Open-Meteo 当前天气）：

```json
{
  "segments": [
    {
      "segment_id": "R_NW_01",
      "name": "北五环主路",
      "road_type": "expressway",
      "lane_count": 3,
      "speed_limit": 80,
      "length_m": 155,
      "node_degree_max": 3,
      "node_degree_mean": 2.5
    }
  ],
  "timestamp": "2026-12-15T08:30:00",
  "fetch_weather": false
}
```

`risk_score` 在请求内做百分位排序；只有一条道路时恒为 0.5，适合整路网批量预测，
不适合拿单条结果与别的批次比较。

### 2.3 真正要北京本地精度时的数据路线

目前没有可匿名下载、带坐标和时间的北京事故公开数据可用。已检索到的真实数据：

- 国家基础学科公共科学数据中心 **北京市历史交通事故数据**
  （CSTR:16666.11.nbsdc.tu5dacst；2015 年；6.79 MB；元数据标“完全共享”，
  实际文件需注册并提交数据申请）。来源：2015 年北京交警现场勘测记录，覆盖五环、
  八达岭高速测试路段。
  <https://nbsdc.cn/general/dataDetail?id=61934d5799f1de45b820742d>
- **基于北京市道路事故事件和小汽车 OD 的交通态势图谱数据**
  （CSTR:16666.11.nbsdc.asmwnsrd；111.8 MB；约 80 万条；含事故、拥堵、OD、link、
  经纬度、速度）。
  <https://nbsdc.cn/general/dataDetail?id=63159e3b99f1de693a69d25e&type=1>

这两份数据需要 NBSDC 账号、数据申请与审批；未登录调用文件下载接口会返回 403。
拿到本地文件后，替换 `prepare_nyc_road_risk.py` 的数据源和道路字段，重跑同一套
case-control + 时间切分 + XGBoost 评估即可。届时报告北京本地指标，而不是拿 NYC
模型充当北京精度。

## 3. 真实数据来源（本轮实际使用）

| 用途 | 数据集 | 获取方式 | 许可/备注 |
|---|---|---|---|
| 实时风险标定 | NGSIM US-101 车辆轨迹 | U.S. DOT `8ect-6jqj`；本机用 `Rim-El-Ballouli/NGSIM-US-101-trajectory-dataset-smoothing` 公开衍生副本 | NGSIM 官方数据（CC BY-SA 3.0 门户声明）；衍生副本做了 Savitzky-Golay 平滑，结果文件记录了来源 |
| 道路事故标签 | NYC Motor Vehicle Collisions 2024 上半年 | NYC OpenData `h9gi-nx95` | 公开数据；需按门户条款使用 |
| 道路静态属性 | NYC Street Centerline (CSCL) | NYC OpenData `inkn-q76z` | 122,360 条中心线，过滤后 110,514 条 |
| 天气 | Open-Meteo 逐小时历史天气 | <https://open-meteo.com/en/docs/historical-weather-api> | 公开 API |
| GSNet 原任务 | 官方 NYC 2013 / Chicago 2016 网格数据 | 本地 `traffic_predict/GSNet/data.zip` | 官方数据，真实；北京结果另当别论 |

## 4. 验证与产物

```powershell
pytest tests/test_risk.py tests/test_road_risk.py -q
```

本轮结果：10 个风险测试全部通过。原 `tests/test_core.py` 中 5 个 native C++ 扩展
相关测试失败是因为本机尚未编译 `yolobase_native`，与风险改动无关；其余 22 个通过、
11 个跳过。

另外做了引擎回放校验：把 NGSIM US-101 前 300 s 逐帧输入 `RealtimeRiskEngine`，
在 5 s 检查点上比较流式冲突数（不同冲突对数）与离线标定统计，58/58 个窗口完全
一致（`training/risk/validate_realtime_engine_ngsim.py`，结果在
`data/risk/ngsim_engine_validation.json`）。

端到端冒烟：用 `ultralytics` 后端 + `models/yolo11n.pt`（CPU）跑 2 路 synthetic
traffic，20 s 内 `RiskAssessmentPlugin` 已在两个 stream 上输出风险；无冲突 stream
为 0，冲突 stream 随 4/6/8 个冲突对输出 0.46/0.60/0.71（与公式
`1-exp(-N/6.492)` 一致）。道路风险 API 的 `/model` 与 `/predict` 也用
FastAPI TestClient 验证返回 200。

主要产物：

- `configs/realtime_risk_calibration.json`
- `configs/nyc_road_risk_model.json`
- `models/road_risk/nyc_road_risk_15min.ubj`
- `data/risk/sandbox_demo/sandbox_road_risk.html`、`.csv`、`_summary.json`
- `data/risk/ngsim_engine_validation.json`
- `docs/ROAD_RISK_MODEL_COMPARISON.md` 与 `data/risk/model_*.json`
- `docs/ROAD_RISK_INFERENCE_SPEED.md`、`data/risk/deep_model_results.json`、
  `data/risk/inference_speed_benchmark.json`
- 两份详细实验报告：`docs/EXPERIMENT_REPORT_REALTIME_RISK.md`、
  `docs/EXPERIMENT_REPORT_ROAD_RISK.md`（均附 `.docx`）
- 深度模型的 `.pt/.zip` 权重是本地训练产物，可由
  `training/risk/train_deep_risk_models.py` 重新生成，不随仓库提交。
- `training/risk/*.py` 与 `training/risk/README.md`

## 5. 答辩口径建议

1. **实时风险**：“我们没有声称训练过事故概率模型；改为依据车辆真实运动学的
   TTC/DRAC 替代安全指标，形成可解释的冲突风险指数，并用 NGSIM 真实轨迹标定。
   没有冲突时风险为 0，而不是用占位权重制造数值。”
2. **道路事故风险**：“线上模型使用 XGBoost，训练于 NYC 2024 真实事故标签 + 真实
   道路属性 + 真实天气，按时间切分评估。北京/沙盘当前没有公开真实事故标签，因此只展示经过特征
   迁移的相对风险先验，并明确不把它称为北京事故概率。”
3. **原 GSNet 北京迁移**：“该部分数据与指标来自模拟脚本，不再使用；官方 GSNet
   NYC/Chicago 数据本身是真实的，本地 NYC checkpoint 的真实 test 指标为
   RMSE 7.615 / Recall 33.16% / MAP 0.1787（epoch 23）。”
4. **如果被问为什么不用原 LSTM/GSNet 的北京指标**：直接回答“无法从可追溯的真实
   数据复现，因此我们选择可复现的真实数据替代；北京本地精度需要先获得 NBSDC
   数据申请后的真实事故记录再报告。”
