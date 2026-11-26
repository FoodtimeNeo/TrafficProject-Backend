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
   - `pytorch_fast`：零额外依赖，绕过 Ultralytics CPU 预处理，Pinned Memory → GPU 批量 LetterBox/归一化 → `model.model(x)` → GPU 批量 NMS。
   - `tensorrt`：自动导出 `.pt → .onnx → .engine (FP16)` 并缓存到 `models/cache/`，通过 PyTorch CUDA 张量指针零拷贝执行 `execute_async_v3`。
   - `ultralytics`：保留作为精度/速度对照基线。

3. **可插拔业务插件层 (`yolobase/plugins/`)**
   - 继承 `BasePlugin` 即可挂载任意下游业务（默认内置 `TrafficAnalyticsPlugin`，完整保留 8 字段 LSTM 特征输出与 15 分钟滑动窗口累计统计）。

4. **内置压测源 + 轻量验证前端 (`frontend/index.html`)**
   - 内置 1~60 路真实车辆素材多车道合成压测源（不依赖外部 RTSP 即可满载验证检测、跟踪与车速）。
   - 前端提供实时帧率监控、各阶段耗时拆解、运行时热切换后端/模型/并发路数、以及按需 MJPEG + Canvas 抽样预览。

## 快速启动

```powershell
# 1. 如修改了 C++ 代码，重新编译 MSVC 扩展
python scripts/build_native.py

# 2. 运行单元测试与精度对齐验证
pytest tests/test_core.py -v

# 3. 运行 30 路端到端对比压测
python scripts/benchmark_suite.py

# 4. 启动后端服务与验证前端（浏览器打开 http://localhost:8080）
python main.py
```
