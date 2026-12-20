# YoLoEx — 高吞吐多路并发 YOLO 通用后端基底（Python + MSVC C++20 + TensorRT）

面向 30+ 路实时视频流分析的通用 YOLO 后端基础框架，兼顾 **精度（高精度 `imgsz=640` + 完整 ByteTrack）、稳定性（MSVC 同 CRT 零崩溃 + 零死锁调度）、速度（GPU 批量预处理 + TensorRT FP16 + C++20 批量后处理）**。

## 核心架构

1. **C++20 原生内核 (`native/` → `yolobase/native/yolobase_native.pyd`)**
   - 强制使用 **MSVC (Visual Studio 2022)** 编译，与 Windows 版 Python 3.12 / PyTorch / OpenCV / SciPy 100% 同 CRT 兼容。
   - `NativeFrameHub`：每路独立双缓冲最新帧槽，零全局锁争抢，直接向 CUDA Pinned Memory 连续打包。
   - `NativeByteTracker`：完整 C++20 8 维卡尔曼滤波 + 匈牙利最优分配 + 两阶段高低分关联 + 丢失轨迹恢复（彻底消除遮挡断 ID）。
   - `NativeKinematics`：基于真实单调时间戳测速（支持 BEV 透视矩阵 / 消失点非均匀缩放）、真实加速度计算、同车道前车车头间距与越线车流计数。
   - `NativeStreamEngine`：**单次释放 GIL 完成全批次 30 路跟踪与运动学计算**（实测 < 1.5ms/批）。
   - 全部模块均内置纯 Python 回退实现（`config.yaml` 中 `native.enabled: false` 一键切换）。

2. **三后端统一 GPU 推理层 (`yolobase/inference/`)**
   - `tensorrt`：支持 **TensorRT 11 强类型 FP16 与 ModelOpt INT8 Q/DQ 量化**、**静态满批 CUDA Graph 捕获回放**、独立非默认 CUDA Stream、以及 **GPU 零拷贝道路 ROI 裁剪**，首次自动导出缓存至 `models/cache/`。
   - `pytorch_fast`：零额外依赖，绕过 Ultralytics CPU 预处理，Pinned Memory → GPU 批量 ROI/LetterBox/归一化 → `model.model(x)` → GPU 批量 NMS。
   - `ultralytics`：保留作为精度/速度对照基线。
   - 支持 **交错跳帧卡尔曼插值 (`detect_stride=1/2/3`)**：每 K 帧做一次 GPU 检测，中间帧通过 C++20 `NativeByteTracker::predict_only()` 平滑外推，轻松扩展至 **60+ 路**高并发或 `YOLO11l` 大模型。

3. **可插拔业务插件层 (`yolobase/plugins/`)**
   - 继承 `BasePlugin` 即可挂载任意下游业务（默认内置 `TrafficAnalyticsPlugin`，完整保留 8 字段 LSTM 特征输出与 15 分钟滑动窗口累计统计）。

4. **道路标注、提精训练与量化工具链 (`training/`)**
   - `training/auto_label.py`：运动去重抽帧 + 大模型预标注（同时导出 YOLO `.txt` 与 **X-AnyLabeling** `.json`）。
   - `training/dataset_audit.py`：数据集体检、远端微小框统计与高置信度漏标挖掘。
   - `training/nwd_loss.py` & `training/train_road.py`：支持 **NWD 远端小目标混合损失**、**CWD 教师→学生知识蒸馏**、**ModelOpt INT8 QAT 量化感知微调** 与一键导出 TensorRT 11 引擎（详见 [training/README.md](training/README.md)）。

5. **内置压测源 + 轻量验证前端 (`frontend/index.html`)**
   - 内置 1~60 路真实车辆素材多车道合成压测源（不依赖外部 RTSP 即可满载验证检测、跟踪与车速）。
   - 前端提供实时帧率监控、各阶段耗时拆解、运行时热切换后端/模型/并发路数、以及按需 MJPEG + Canvas 抽样预览。

## 快速启动

在新机器上比较部署方案时，可用 `python scripts/benchmark_deployment.py site-baseline.yaml site-candidate.yaml --seconds 120 --repeats 2 --output deployment.jsonl` 测量现有配置的逐路实际检测 FPS 和全窗口 P95 延迟。配置示例与验收口径见[部署测试交接](TEST_HANDOFF.md#11-在部署机器选择优化项)。

```powershell
# 1. 首次克隆或修改 C++ 代码后，编译 MSVC 扩展
python scripts/build_native.py

# 2. 运行单元测试与精度对齐验证
pytest tests/test_core.py -v

# 3. 运行 30 路端到端对比压测
python scripts/benchmark_suite.py

# 4. 启动后端服务与验证前端（浏览器打开 http://localhost:8080）
python main.py

# 5. 对接 TrafficProject-Sandbox（30 路 RTSP rtsp://127.0.0.1:8554/cam01..cam30）
python -c "import uvicorn; from yolobase.config import load_config; from yolobase.api import create_app; uvicorn.run(create_app(load_config('config.sandbox.yaml')), host='0.0.0.0', port=8080)"
```

### 30 路沙盘逐帧检测基准

同机测试使用 [config.sandbox.benchmark.yaml](config.sandbox.benchmark.yaml)。沙盘本机配置使用 30 路、640×360，推流目标设为 30 FPS。后端使用道路五类权重、TensorRT FP16、CUDA Graph 和 Fused CUDA Letterbox，检测输入为 384×640，每批最多 15 帧。关闭跳帧，对管线取到的每帧执行 YOLO。传统视觉与 CPU 上的 RT-DETR 复核保持开启。

将 `road5_yolo26s_tight.pt` 和 `rtdetr-l.pt` 放进 `models/`，在目标机编译原生扩展并启动沙盘。使用以下命令运行后端，或单独使用后面的压测命令。

```powershell
python main.py --config config.sandbox.benchmark.yaml
```

在 RTX 4060 Ti 16 GB 上对照 INT8 时，将 64 张有代表性的沙盘画面放入本机的 `models/cache/calibration/sandbox`，再生成 INT8 配置。INT8 使用独立缓存路径，便于在目标 GPU 上生成对应引擎。替换校准集后使用新的缓存目录。

```powershell
$variant = Get-Content -Raw -Encoding UTF8 config.sandbox.benchmark.yaml
$variant = $variant.Replace('precision: "fp16"', 'precision: "int8"')
$variant = $variant.Replace('calib_dir: ""', 'calib_dir: "models/cache/calibration/sandbox"')
$variant = $variant.Replace('engine_cache_dir: "models/cache"', 'engine_cache_dir: "models/cache/benchmark-int8"')
New-Item -ItemType Directory -Path logs -Force | Out-Null
Set-Content -Path logs/config.sandbox.benchmark.int8.yaml -Value $variant -Encoding UTF8
python scripts/benchmark_deployment.py config.sandbox.benchmark.yaml logs/config.sandbox.benchmark.int8.yaml --seconds 60 --repeats 2 --output logs/sandbox-benchmark.jsonl
```

压测脚本直接启动推理管线，压测期间应停止单独运行的后端进程。比较 `detected_fps`、最慢一路以及全窗口 P95 帧龄，并记录沙盘实际生成的新画面率。RTSP 推流可重复最近的画面来补足目标帧率。

## 道路风险模块（真实数据替代方案）

本仓库把原来两条“不可追溯”的风险链路改成了可运行、可复现的真实数据实现：

1. **实时道路风险评估**：不依赖占位 LSTM 权重，直接由跟踪器的车速、前车 ID、
   车头间距计算 TTC/DRAC 冲突，15 s 滑窗聚合为冲突风险指数，并用真实 NGSIM
   US-101 轨迹标定（`yolobase/risk/`）。
2. **道路事故风险预测**：用 NYC 2024 真实事故、NYC Street Centerline 真实道路属性、
   Open-Meteo 真实天气训练 15 分钟 case-control XGBoost 模型
   （`models/road_risk/nyc_road_risk_15min.ubj`）；沙盘道路只做特征迁移的相对风险
   先验，不声称北京事故概率。

新增接口：

- `GET /api/v1/streams/{stream_id}/risk`、`GET /api/v1/risks`、`GET /api/v1/risks/reference`
- `POST /api/v1/risk/roads/predict`、`GET /api/v1/risk/roads/model`

详细审计、数据来源、指标与答辩口径见 [docs/RISK_REPLACEMENT.md](docs/RISK_REPLACEMENT.md)；
训练/复现命令见 [training/risk/README.md](training/risk/README.md)。
模型对比（CatBoost/XGBoost/LightGBM/MLP/FT-Transformer/TabM/TabNet/TabICL 等）见
[docs/ROAD_RISK_MODEL_COMPARISON.md](docs/ROAD_RISK_MODEL_COMPARISON.md)。
深度模型（MLP/FT-Transformer/TabM/TabNet）训练与 CPU 推理速度表见
[docs/ROAD_RISK_INFERENCE_SPEED.md](docs/ROAD_RISK_INFERENCE_SPEED.md)；最终选定 XGBoost。

### 两份详细实验报告

- 实时方案：[Markdown](docs/EXPERIMENT_REPORT_REALTIME_RISK.md) · [Word](docs/EXPERIMENT_REPORT_REALTIME_RISK.docx)
- 道路事故风险方案：[Markdown](docs/EXPERIMENT_REPORT_ROAD_RISK.md) · [Word](docs/EXPERIMENT_REPORT_ROAD_RISK.docx)
