# YoLoEx 30 路道路检测全链路实验与工程交接文档

- **交接日期**：2026-11-28
- **项目路径**：`<项目根目录>`
- **对应实验路线**：[TEST_HANDOFF.md](TEST_HANDOFF.md)
- **本次完整日志目录**：`logs/road-test-20261128-010508/`
- **补充测试资源目录**：`logs/test_assets/`（均已被 `.gitignore` 忽略，不污染 Git 仓库）
- **Git 基线**：`0ce6350`（`feat(road-8cls): end-to-end 8-class data pipeline, quality verifier, YOLO26 NMS-Free, transferable CWD distillation & eval suite`）

---

## 1. 交接摘要与核心发现

本轮已补齐此前缺失的三类现场资源（公开固定机位高速公路监控视频、本地 MediaMTX 30 路真实 RTSP TCP 推流服务、同录像 `0.25` vs `0.15` 人工逐帧精度核查），完整跑通 [TEST_HANDOFF.md](TEST_HANDOFF.md) 全部 6 个章节。

### 核心结论

1. **融合预处理在 GPU 受限场景收益显著且数值零误差**：
   - 272 张道路测试图输入校验 `maximum network-input error = 0`，`CUDA Graph = True`。
   - 960 合成源（`1280×720 → 960×544`，INT8，30 路，`detect_stride=1`）下，`stock` **12.57 FPS/路** → `fused` **14.98 FPS/路（+19.2%）**，单路最慢与均值完全一致（`14.97–15.00/cam`），GPU 利用率 **90.9%**（均值 98.1 W）。
2. **真实密集道路视频暴露两大 CPU 瓶颈，优先级高于预处理融合**：
   - **瓶颈一（1080p 软解 + CPU 缩放）**：30 路 `1920×1080 H.264 5.60 Mbps` 软解并 `cv2.resize(..., INTER_AREA)` 缩放到 720p 时，吞吐骤降至 **1.47–2.20 FPS/路**，GPU 利用率仅 **15.0%**（18.0 W）；改用同画面 **原生 `1280×720 H.264 2.02 Mbps` 子码流**（跳过 CPU 缩放）后，吞吐立即提升 **4.2 倍**至 **6.00–6.90 FPS/路**（GPU 利用率 43.7%）。
   - **瓶颈二（高密度场景 `track_kinematics_ms` 飙升）**：30 路真实 RTSP 服务（`rtsp.jsonl`，30/30 全程在线零重连）的逐段耗时拆解证实，虽然 C++20 MSVC 扩展已启用（`native_compiler=MSVC`），但在高密度车流（每帧均值 **67.8 个检测框 / 34.5 条跟踪轨迹**，单批超 2000 框）下，**`track_kinematics_ms` 高达 88.07 ms/批（峰值 122.73 ms）**，超过整个 TensorRT GPU 前向耗时（`77.64 ms`）；同时 30 路 CPU 解码已使入流 `source_fps` 由 30 降至 **18.51 FPS/路**，最终 `infer_fps` 为 **5.13 FPS/路**（GPU 利用率仅 **41.2%**）。
3. **小目标与误报核查（`conf=0.25` vs `0.15`，检测框 vs 跟踪框）**：
   - 在 `vehicles-2.mp4` 1200 帧上，阈值从 `0.25` 降至 `0.15` 使小目标（`<32×32 px`）检测框增加 **+49.3%**（`34.58 → 51.63/帧`），并在重度货车遮挡帧（如 `00:36.0`）帮 ByteTrack 挽回 **+29.4%** 连续轨迹；但在极密帧（`00:27.0`）会触及 `max_det=100` 上限并引入同位重复框及 `Car/Van` 跨类重复框。
   - **检测框与跟踪框落差显著**：由于 ByteTrack `new_track_thresh=0.50`，大量 `conf ∈ [0.25, 0.49]` 的有效检测框（含中景货车）不会立即起新跟踪框，现场排查“漏检”时必须明确区分看的是检测框还是跟踪框。

### 任务完成状态总览

| 章节与项目 | 状态 | 产物路径 |
|---|---|---|
| 第 1 节：环境校验与全程 1 Hz GPU 遥测 | ✅ 完成 | `logs/road-test-20261128-010508/env.txt`、`gpu.csv`（Part 1，343 点）、`gpu-part2.csv`（Part 2，729 点） |
| 第 2 节 ①：960 合成源 30 路压测 | ✅ 完成 | `logs/road-test-20261128-010508/01-synthetic-960.txt` |
| 第 2 节 ②：960 真实道路录像 30 路解码压测（1080p 与 720p 双对照） | ✅ 完成 | `logs/road-test-20261128-010508/02-video-960.txt`（1080p→720p）、`02b-video-720p-960.txt`（原生 720p） |
| 第 3 节：640 合成源历史基线对照 | ✅ 完成 | `logs/road-test-20261128-010508/03-synthetic-640.txt` |
| 第 4 节：30 路真实 RTSP 服务（端口 8081）1 分钟指标采集与瓶颈定位 | ✅ 完成 | `logs/road-test-20261128-010508/rtsp.jsonl`、`logs/rtsp-local.yaml` |
| 第 5 节：同录像小目标/遮挡/误报逐帧人工核查（`0.25` vs `0.15`） | ✅ 完成 | `logs/road-test-20261128-010508/05-accuracy-audit/`（`audit_summary.json` + 5 组原图/0.25/0.15/放大对比面板） |
| 第 6 节：回传模板与业务目标容量规划 | ✅ 完成 | 见本文第 6、7 节 |

---

## 2. 实验环境与补充资源清单

### 2.1 本机软硬件基线

| 项目 | 实测值 |
|---|---|
| GPU / 驱动 | NVIDIA GeForce RTX 4070 Laptop GPU（8188 MiB VRAM），驱动 `616.56`，最大功耗上限 `140.00 W` |
| 供电与电源模式 | AC 接电（电量 98%），Windows 高性能模式（GUID `8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`） |
| Python 与框架 | Python `3.12.9` / PyTorch `2.11.0+cu128` / CUDA `12.8` / TensorRT `11.5.0.63` / CuPy `14.2.0` / OpenCV `4.13.0` |
| 模型与引擎 | `train/runs/road_26m_nwd/weights/best.pt`（道路 8 类：`Person/Car/Van/Bus/Truck/MotorBike/Bike/Tricycle`）；INT8 校准集 `train/datasets/road_8cls/images/val` |
| 缓存引擎 | `best_9978e3a9_544x960_b30_int8_sm89_trt11.5.0.63.engine`（23.25 MB）；`best_9978e3a9_480x640_b30_int8_sm89_trt11.5.0.63.engine`（23.15 MB） |

### 2.2 本轮补充获取并留存的测试资源（`logs/test_assets/`）

| 资源 | 来源与规格 | 用途 |
|---|---|---|
| `logs/test_assets/vehicles-2.mp4` | 公开示例库 Roboflow Supervision（`media.roboflow.com/supervision/video-examples/vehicles-2.mp4`）；**H.264、`1920×1080`、标称 `29.970 FPS`、42.54 s（1275 帧）、5.60 Mbps、29.78 MB**；固定高架桥机位、阴天傍晚多车道密集客货车流，含远端小车、阴影与遮挡 | ② 1080p→720p 压测（`02-video-960.txt`）及第 5 节精度回查 |
| `logs/test_assets/vehicles-2-720p.mp4` | 由 `vehicles-2.mp4` 经本地 `ffmpeg 7.1`（`imageio_ffmpeg`）转码的同画面监控子码流：**H.264 Main、`1280×720`、`30.000 FPS`、GOP=30、2.02 Mbps、10.73 MB** | ② 原生 720p 对照（`02b-video-720p-960.txt`）及第 4 节 30 路 RTSP 推流源 |
| `logs/test_assets/vehicles.mp4` | Roboflow Supervision 4K 双向高速备选片（H.264、`3840×2160`、`25.000 FPS`、21.52 s、13.14 Mbps、35.35 MB） | 留作后续高空稀车流备选素材 |
| `logs/test_assets/mediamtx/` | 官方 **MediaMTX v1.21.4**（`mediamtx.exe` + `mediamtx-road.yml`），配合 `ffmpeg -re -stream_loop -1 -c copy` 零转码推流，对外提供 `rtsp://127.0.0.1:8554/cam01`–`cam30` 30 条独立 TCP RTSP 流 | 第 4 节真实 30 路 RTSP 接入压测 |

---

## 3. 速度压测与 GPU 遥测汇总（第 2、3 节）

### 3.1 四组 30 路压测原始输出（每窗口 30 秒，固定 `conf=0.25`、`detect_stride=1`）

#### ① `01-synthetic-960.txt`（合成源 `1280×720 → 960×544`）
```text
Compared 272 road images, maximum network-input error 0
NVIDIA GeForce RTX 4070 Laptop GPU, best_9978e3a9_544x960_b30_int8_sm89_trt11.5.0.63.engine, CUDA Graph True
stock  378.0 total FPS, 12.60/cam, slowest 12.60/cam, mean batch cycle 79.44 ms
fused  450.0 total FPS, 15.00/cam, slowest 15.00/cam, mean batch cycle 66.41 ms
fused  449.0 total FPS, 14.97/cam, slowest 14.97/cam, mean batch cycle 67.74 ms
stock  376.0 total FPS, 12.53/cam, slowest 12.53/cam, mean batch cycle 79.47 ms
```

#### ②A `02-video-960.txt`（真实录像 `vehicles-2.mp4`：`1920×1080 H.264 5.60 Mbps` × 30 解码 → 缩放到 `1280×720` → `960×544`）
```text
Compared 272 road images, maximum network-input error 0
NVIDIA GeForce RTX 4070 Laptop GPU, best_9978e3a9_544x960_b30_int8_sm89_trt11.5.0.63.engine, CUDA Graph True
stock  44.0 total FPS, 1.47/cam, slowest 1.47/cam, mean batch cycle 715.22 ms
fused  44.0 total FPS, 1.47/cam, slowest 1.47/cam, mean batch cycle 664.18 ms
fused  66.0 total FPS, 2.20/cam, slowest 2.20/cam, mean batch cycle 449.12 ms
stock  48.0 total FPS, 1.60/cam, slowest 1.60/cam, mean batch cycle 653.67 ms
```

#### ②B `02b-video-720p-960.txt`（同画面子码流 `vehicles-2-720p.mp4`：`1280×720 H.264 2.02 Mbps` × 30 解码，无缩放 → `960×544`）
```text
Compared 272 road images, maximum network-input error 0
NVIDIA GeForce RTX 4070 Laptop GPU, best_9978e3a9_544x960_b30_int8_sm89_trt11.5.0.63.engine, CUDA Graph True
stock  207.0 total FPS, 6.90/cam, slowest 6.90/cam, mean batch cycle 161.14 ms
fused  194.0 total FPS, 6.47/cam, slowest 6.47/cam, mean batch cycle 142.44 ms
fused  207.0 total FPS, 6.90/cam, slowest 6.90/cam, mean batch cycle 147.43 ms
stock  180.0 total FPS, 6.00/cam, slowest 6.00/cam, mean batch cycle 157.72 ms
```

#### ③ `03-synthetic-640.txt`（历史基线对照：合成源 `640×480 → 640×480`）
```text
Compared 272 road images, maximum network-input error 0
NVIDIA GeForce RTX 4070 Laptop GPU, best_9978e3a9_480x640_b30_int8_sm89_trt11.5.0.63.engine, CUDA Graph True
stock  781.0 total FPS, 26.03/cam, slowest 26.03/cam, mean batch cycle 37.97 ms
fused  822.4 total FPS, 27.41/cam, slowest 27.30/cam, mean batch cycle 34.39 ms
fused  814.4 total FPS, 27.15/cam, slowest 26.93/cam, mean batch cycle 33.68 ms
stock  771.8 total FPS, 25.73/cam, slowest 25.70/cam, mean batch cycle 38.13 ms
```

### 3.2 横向对比与 GPU 遥测统计（`gpu.csv` + `gpu-part2.csv`）

| 组别 | 原预处理均值（/cam） | 融合均值（/cam） | 最慢单路（fused） | 批周期（stock → fused） | GPU 功耗（均值 / 峰值） | GPU 温度（均值 / 峰值） | GPU 利用率均值 | 显存均值 | 瓶颈判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 合成源 `640→640`（上次 26.0 / 27.9） | 25.88 | 27.28（+5.4%） | 26.93–27.30 | 38.05 → 34.04 ms | 96.0 / 132.1 W | 83.2 / 88°C | 84.5% | 2838 MiB | GPU 为主（连跑后热饱和微降频） |
| 合成源 `720p→960`（上次 12.5 / 14.8–14.9） | 12.57 | **14.98（+19.2%）** | **14.97–15.00** | 79.46 → **67.08 ms** | **98.1 / 143.8 W** | 81.3 / 87°C | **90.9%** | 3822 MiB | **GPU 受限**（融合收益完全兑现） |
| 真实 720p H.264 × 30（`vehicles-2-720p`） | 6.45 | 6.68（+3.6%） | 6.47–6.90 | 159.43 → 144.94 ms | 59.5 / 136.8 W | 68.9 / 75°C | **43.7%** | 3923 MiB | **CPU 密集跟踪 + 30 路软解受限** |
| 真实 1080p H.264 × 30 → 720p（`vehicles-2`） | 1.53 | 1.83 | 1.47–2.20 | 684.45 → 556.65 ms | **18.0 / 26.3 W** | 55.9 / 61°C | **15.0%** | 3926 MiB | **1080p 软解 + `INTER_AREA` 严重打满 CPU** |
| 30 路真实 RTSP 服务（`rtsp.jsonl`，原预处理） | **5.13** | —（服务未合入融合） | 5.13（30 路均值一致） | **194.04 ms** | 50.6 / 96.2 W | 67.6 / 75°C | **41.2%** | 3836 MiB | **CPU 跟踪（88.1 ms）+ RTSP 软解** |

> 对比说明：`TEST_HANDOFF.md` 第 3 节中曾测得“道路测试图生成的 H.264 短片 11.8 → 13.6/cam”，明显高于本轮真实密集高速录像（6.45 → 6.68/cam），核心差异在于本轮 `vehicles-2` 每帧有 **68–71 个车辆目标**（远高于测试图静态拼接短片），触发了 C++20 跟踪与插件的 CPU 瓶颈（详见第 4 节）。

---

## 4. 真实 30 路 RTSP 服务分段诊断（第 4 节）

- **测试配置**：`logs/rtsp-local.yaml`（`ingest.mode=rtsp`，30 路 `cam-01`–`cam-30` 分别拉取 `rtsp://127.0.0.1:8554/cam01`–`cam30`，TCP 传输，源流为 `vehicles-2-720p.mp4` 1280×720 30 FPS H.264；推理 `tensorrt` / `int8` / `imgsz=960` / `batch_size=30` / `detect_stride=1` / `conf=0.25` / `CUDA Graph=True` / `use_native=True (MSVC)`）。
- **采样文件**：`logs/road-test-20261128-010508/rtsp.jsonl`（`01:39:05`–`01:40:04`，连续 30 次×2 秒）。
- **稳定性**：30 路独立流 ID 在 32 秒内全部上线，采样 1 分钟期间 **30/30 全程 `online`，0 次重连（`max_reconnect=0`）**。

### 4.1 管线逐段耗时与流级指标（30 次采样均值 / 范围）

| 指标 | 均值 | 最小 | 最大 | 占比 / 诊断 |
|---|---:|---:|---:|---|
| `total_fps` / `per_stream_fps` | **153.74 FPS** / **5.13/cam** | 128.60 / 4.29 | 180.50 / 6.02 | 30 路每路均值完全一致（5.13/cam） |
| `avg_batch_fill` | **30.00** | 30.00 | 30.00 | 满批无缺帧等待 |
| `source_fps`（每路发布给管线帧率） | **18.51/cam** | 18.14 | 18.76 | 推流源为 30 FPS；30 路 CPU 解码争抢使入流降到 ~18.5 FPS |
| `infer_fps`（每路实际推理帧率） | **5.13/cam** | 5.13 | 5.13 | 明显低于 `source_fps`，**主瓶颈在批处理周期** |
| **`cycle_ms`（整批总周期）** | **194.04 ms** | 166.39 ms | 229.41 ms | `1000 / 194.04 ≈ 5.15 batches/s` |
| ├ `pack_ms`（Pinned 打包） | 12.17 ms | 9.61 ms | 15.33 ms | 6.3%（受 30 线程 CPU 竞争拉长） |
| ├ `preprocess_ms`（异步提交） | 1.46 ms | 0.58 ms | 3.58 ms | 0.8%（CUDA 同步计入 `forward_ms`） |
| ├ `forward_ms`（TRT INT8 + CG） | **77.64 ms** | 76.03 ms | 78.71 ms | 40.0%（与合成源 79 ms 基本一致，GPU 极其稳定） |
| ├ `nms_ms`（GPU 解码/NMS） | 5.32 ms | 4.20 ms | 6.93 ms | 2.7% |
| ├ **`track_kinematics_ms`（ByteTrack+运动学）** | **88.07 ms** | **64.45 ms** | **122.73 ms** | **45.4% — 最大单一瓶颈！超过整个 GPU 推理** |
| └ `plugin_ms`（构造对象+交通统计） | 9.31 ms | 6.35 ms | 12.85 ms | 4.8%（每批构造 ~1035 个 Python `TrackedObject`） |
| 单帧平均检测框 / 跟踪框 | **67.8 dets / 34.5 tracks** | — | — | 整批约 2034 检出 / 1035 轨迹 |

### 4.2 瓶颈分段结论（回答 `TEST_HANDOFF.md` 第 4 节的核心问题）

1. **为什么 `infer_fps`（5.13）远低于 `source_fps`（18.51）**：`forward_ms` 仅占 77.64 ms，而 **`track_kinematics_ms` 独占 88.07 ms（峰值 122.73 ms）**，叠加上 `pack_ms`（12.17 ms）与 `plugin_ms`（9.31 ms），CPU 侧合计消耗 **109.55 ms/批**，令 GPU 超过一半时间处于空等（利用率仅 41.2%）。
2. **为什么 `source_fps` 也从 30 降到了 18.51**：30 路 CPU 软件 H.264 解码与单线程/重负载跟踪进程争抢 CPU 核心，即便采用 720p 2 Mbps 码流，软件解码线程仍无法跑满 30 FPS。
3. **与现场“15 FPS/路”现象的对照**：
   - 若现场道路车流较稀（~5–15 车/帧）且使用 640 或稀疏 960 场景，GPU 960 推理本身上限就在 **12.5–15.0 FPS/路**（见第 3 节合成源实测）；
   - 若现场同样面临密集高车流（50–70 车/帧）或 1080p 软解，则会触发与本轮 `rtsp.jsonl` 相同的 CPU 跟踪与解码瓶颈，实测会进一步跌至 5–7 FPS/路（1080p 软解甚至跌至 1.5–2.2 FPS/路）。

---

## 5. 小目标与误报逐帧回查（第 5 节）

对 `vehicles-2.mp4` 前 1200 帧（40.04 s，`1920×1080 → 1280×720`，`imgsz=960`，TensorRT INT8）在完全相同的 `NativeStreamEngine`（ByteTrack：`track_high_thresh=0.45`、`track_low_thresh=0.15`、`new_track_thresh=0.50`）下分别跑通 **`conf=0.25`** 与 **`conf=0.15`**，并将 5 个等距代表时刻的原图、0.25 叠加图、0.15 叠加图和远端裁剪三联面板保存至 `logs/road-test-20261128-010508/05-accuracy-audit/` 后逐帧人工核查。

### 5.1 1200 帧量化统计对照

| 指标（每帧均值，1200 帧） | `conf=0.25` | `conf=0.15` | 变化幅度 |
|---|---:|---:|---:|
| 检测框总数（`det`） | 70.62 | 91.95 | **+30.2%**（极密帧触及 `max_det=100`） |
| 小目标检测框（`<32×32 px`） | 34.58 | 51.63 | **+49.3%** |
| 跟踪框总数（`trk`） | 47.13 | 52.42 | **+11.2%** |
| 小目标跟踪框（`<32×32 px`） | 19.40 | 23.29 | **+20.1%** |
| 类别分布（检测框累计） | Car 81300 / Truck 2736 / Bus 386 / Person 165 / Van 156 | Car 105271 / Truck 3560 / Bus 700 / Van 540 / Person 266 | Van/Bus 增幅大，但伴随 `Car/Van` 叠框 |

### 5.2 人工逐帧核查典型样例表（均已目视复核渲染面板）

| 编号 | 录像名 & 时间戳（帧号） | 车道 / 画面位置（1280×720 坐标） | 人工看到的目标 | 检测框 / 跟踪框核查结果（`0.25` vs `0.15`） | 问题归因与建议 |
|---|---|---|---|---|---|
| **例 1** | `vehicles-2.mp4`<br>`00:03.0`（f90） | 上方高架桥面横向主道（`x≈540..940, y≈265..335`）及下层左向最外车道近景（`x≈230..315, y≈515..605`） | ① 桥面横向白色大型半挂牵引货车（`United`）；② 左下近景白色商用厢式货车/Van | **检测框与跟踪框在 `0.25` 和 `0.15` 下均完全漏检**；同帧右下角被前车部分遮挡的灰车（`x≈989..1071, y≈580..641`）在 `0.25` 漏检、`0.15` 找回检测框（`Car 0.205`）但无跟踪框 | 视角与车型域差（横向长挂车、北美白厢车），调低阈值无效，需补场景数据微调 |
| **例 2** | `vehicles-2.mp4`<br>`00:03.0`（f90） | 下层桥洞阴影口左向内道（`x≈581..610, y≈383..414`）及右向远端队尾（`x≈712..760, y≈378..417`） | 桥洞阴影下方多辆 `20–30 px` 远端小轿车（亮灯行驶） | `0.25` **检测框漏检**；`0.15` **检测框找回 6 辆远端小车**（`Car 0.184–0.228`），但同位叠出重复框（`583..607` 双 `Car`）及 `Van 0.237` 歧义框；找回目标多停留在**检测框**（`trk` 仅 37→39） | `0.15` 明显提升远端暗光小车检出，但需注意类间 NMS/去重与 `new_track_thresh` 协同 |
| **例 3** | `vehicles-2.mp4`<br>`00:10.0`（f300） | 高架桥中左段远端（`x≈562..603, y≈293..315`）及桥洞深处左向快车道（`x≈570..618, y≈377..389`） | 桥面远端米色公交车（`41×22 px`）；桥洞深处两辆极远小车（`14×11 px`、`16×11 px`） | `0.25` **检测框与跟踪框均漏检**；`0.15` **检测框成功检出**（`Bus 0.228`、`Car 0.245 / 0.152`），且全帧**跟踪框由 50 增至 57**（挽回多条已有轨迹），但桥面新公交车因 `<0.50` 仍无跟踪框 | 960 分辨率配合 `0.15` 可检出 15 px 级极远目标 |
| **例 4** | `vehicles-2.mp4`<br>`00:18.0`（f540） | 下层左向中道近景（`x≈475..565, y≈565..655`）、右向内道近景（`x≈720..815, y≈590..715`）及右向中段货车（`x≈815..886, y≈410..485`） | ① 近景白色 MPV/Van 与 2 辆深色车尾；② 右向中段大厢货 | ① 3 辆近景车在 `0.25`/`0.15` **检测框与跟踪框均漏检**；② 右向大厢货在 `0.25` **已有检测框（`Tru 0.39`）但无跟踪框**（未达 `new_track_thresh=0.50`）；③ `0.15` 在左向红车上多叠出 1 个 `Van 0.153` 跨类误报框 | 现场复核必须明确区分**检测框**与**跟踪框**，避免把“低分未建轨”误判为“漏检” |
| **例 5** | `vehicles-2.mp4`<br>`00:27.0`（f810） | 上方桥面远端小车群（`y≈304..322`）及下层右向密集排队区 | 桥面一排 `10–24 px` 远端小车与下层高密排队车流 | `0.15` 虽检出桥面多辆远端小车，但全帧检测框数触及 **`max_det=100` 上限**（`det` 72→100），引入多处桥面重叠小框，且**跟踪框反降 1 条**（`trk` 48→47） | 高密场景若降阈值到 `0.15`，`max_det=100` 会截断框并放大 `track_kinematics_ms` |
| **例 6** | `vehicles-2.mp4`<br>`00:36.0`（f1080） | 右向两辆白色大厢货后方及左侧相邻车道遮挡夹缝（`x≈691..797, y≈380..415`） | 被大货车半遮挡的多辆远端小轿车（`16–30 px`） | `0.25` 下多辆半遮挡小车漏检且轨迹断裂（`trk=34`）；`0.15` 下**检测框 62→81、跟踪框 34→44（+29.4%）**，显著维持了遮挡连续性；桥面护栏边出现 2 处重复小框（`Car 0.182/0.172`） | 重度遮挡路段 `0.15` 对 ByteTrack 低分续轨价值明显；生产建议折中测试 **`0.18–0.20`** 或仅对远端 ROI 降阈 |

---

## 6. 现场回传模板（完整填报版，对应 `TEST_HANDOFF.md` 第 6 节）

附完整日志包：`logs/road-test-20261128-010508/`（含 `env.txt`、`gpu.csv`、`gpu-part2.csv`、`01-synthetic-960.txt`、`02-video-960.txt`、`02b-video-720p-960.txt`、`03-synthetic-640.txt`、`rtsp.jsonl`、`05-accuracy-audit/`）。

```text
测试时间、供电/性能模式、期望每路检测 FPS（平均 / 最低）：2026-11-28 01:05–01:45（+08:00），AC 接电（电量 98%）、Windows 高性能模式（8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c）、RTX 4070 Laptop 8 GB 功耗上限 140 W（合成源满载均值 96–98 W / 峰值 143.8 W；视频与 RTSP 因 CPU 瓶颈仅 18–60 W）；期望每路检测 FPS（平均 / 最低）：当前暂无业务硬指标，按 30 路典型方案给出三档口径参考（见第 7 节容量矩阵，请业务最终拍板：基础 15 FPS/路=450 FPS、高流畅 20–25 FPS/路=600–750 FPS、满帧 30 FPS/路=900 FPS）
录像编码、原始分辨率和标称 FPS；本次接入宽高及 imgsz：公开高速固定机位录像 vehicles-2.mp4（H.264、原始 1920×1080、29.970 FPS、5.60 Mbps）与同画面 720p 子码流 vehicles-2-720p.mp4（H.264 Main、1280×720、30.000 FPS、2.02 Mbps）；本次统一接入 1280×720 → 网络 960×544（imgsz=960，conf=0.25，INT8，batch=30，detect_stride=1）；另附 640×480 → 640×480 历史对照
实际完成的组别；RTSP 在线路数（如有）：全部组别均已完成——① 01-synthetic-960（stock 12.57 → fused 14.98/cam，+19.2%）、②A 02-video-960 1080p→720p（stock 1.53 → fused 1.83/cam）、②B 02b-video-720p-960 原生 720p（stock 6.45 → fused 6.68/cam）、③ 03-synthetic-640（stock 25.88 → fused 27.28/cam）、④ 真实 30 路 RTSP（MediaMTX TCP，30/30 在线零重连，source_fps 18.51/cam，infer_fps 5.13/cam）、⑤ 1200 帧小目标与误报人工回查（0.25 vs 0.15）
观察到的掉帧、温度/功耗变化、错误或漏检样例时间戳：全程零报错、零无结果流、RTSP 零重连；合成源连跑温度 50→87–88°C（偶有瞬时降频至 1980 MHz）；高密视频/RTSP 暴露两大 CPU 瓶颈（1080p 软解+缩放打满 CPU 令 GPU 利用率跌至 15%；密集 68 车/帧场景下 track_kinematics_ms 飙升至 88.07 ms/批超过 GPU 前向 77.64 ms）；精度回查详见 00:03.0 / 00:10.0 / 00:18.0 / 00:27.0 / 00:36.0 六例（横向大挂车与部分近景白厢车漏检、0.15 显著挽回远端与货车遮挡小车但高密帧触及 max_det=100、new_track_thresh=0.50 导致部分有效检测框未显示为跟踪框）
```

---

## 7. 业务 FPS 目标对照与工程优化路线（接手人行动清单）

### 7.1 30 路并发容量决策矩阵（基于本机 RTX 4070 Laptop 实测）

| 业务期望每路 FPS（平均 / 单路最低） | 整机吞吐需求 | 当前原版管线能否达标 | 达标所需改造路径 |
|---|---:|---|---|
| **~12–15 FPS/路**（最低 ≥ 12） | 360–450 FPS | 仅稀车流合成源接近；真实密集视频/RTSP 仅 5.1–6.7/cam | ① 相机强制走 **720p 子码流**（禁 1080p 软解缩放）；② **并行化 C++20 `NativeStreamEngine::process_batch`**（按 30 路多线程拆批，消除 88 ms 串行跟踪瓶颈）+ NVDEC 硬解；③ 合入 **融合预处理**（960 提升至 ~15/cam） |
| **~20–25 FPS/路**（最低 ≥ 20） | 600–750 FPS | 960 逐帧无法达标（GPU 极限 ~15/cam） | 上述 CPU 优化 + **启用 `detect_stride=2`**（卡尔曼插值输出 25–30 FPS/路，实测 GPU 检测 12–15 FPS/路），或改用蒸馏轻模 `road_26s_kd` / 切回 640 输入（实测 27.3/cam） |
| **30 FPS/路逐帧全检**（最低 ≥ 28） | 900 FPS | 960 INT8 单卡 RTX 4070 Laptop 算力不足（需 2× 算力） | 换装桌面级高算力卡（如 RTX 4080/4090/L40S），或降为 `road_26s_kd` + `640` / `detect_stride=2` |

### 7.2 推荐优化优先级（按收益排序）

1. **P0 — 优化密集场景 `track_kinematics_ms`（88.07 ms → 目标 < 10 ms）**：
   - 检查 `native/src/module.cpp` 与 `native/src/bytetrack.cpp` 中 `NativeStreamEngine::process_batch`：当前 30 路在同一线程串行执行且每帧 68 个目标进入匈牙利匹配；改为 **OpenMP / `std::thread` 线程池按流并行**（4–8 线程，已在释放 GIL 区块内），并优化低分框预过滤与 `plugin_ms`（9.31 ms）的 Python 对象批量构造开销。
2. **P0 — 接入层去 1080p 软解与 CPU 缩放**：
   - 现场相机优先拉取 **720p 子码流（≤ 2–3 Mbps）**；
   - 在 `yolobase/ingest/rtsp_source.py` 开启并验证 `hw_accel=True`（或基于 PyAV/NVDEC 硬件解码直接出帧），避免 30 路软件解码把 `source_fps` 从 30 拉低到 18.5。
3. **P1 — 融合预处理生产化合入**：
   - 将 `scripts/benchmark_road_preprocess.py` 中的融合 CUDA kernel 合入 `yolobase/inference/base.py` / `tensorrt_engine.py`（补齐 ROI 裁剪与 FP16 输入分支，并在 `tests/test_core.py` 加回归测试），使线上服务实享 960 下 **+19.2%** 的 GPU 侧提速。
4. **P1 — 精度与跟踪门限联调**：
   - 结合现场真实摄像头画面，重点补充 **横向视角大货车、特定车尾/厢式车** 标注样本做增量微调；
   - 将 `conf_threshold` 与 ByteTrack `new_track_thresh`（当前 `0.50`）联动标定（例如评估 `conf=0.18–0.20`、`new_track_thresh=0.35–0.40`、`max_det=150`），避免有效检测框无法建轨或高密帧被 `max_det=100` 截断。

### 7.3 仓库与运行环境清理说明

- 所有测试临时进程（MediaMTX、FFmpeg 推流、YoLoEx 8081 服务、`nvidia-smi` 采样）均已停止，8081/8554 端口已释放。
- Git 仓库新增未跟踪文件为 `TEST_HANDOFF.md`、`scripts/benchmark_road_preprocess.py` 与本文档 `HANDOFF_REPORT.md`；全部下载视频、MediaMTX 二进制、本地 RTSP 配置 `logs/rtsp-local.yaml` 与压测日志均位于 `.gitignore` 忽略的 `logs/` 下。
- 若后续替换为真实现场摄像头录像或真实现场 RTSP 列表，只需替换 `logs/rtsp-local.yaml` 中的 `url` 或 `--video` 路径即可按同口径复跑对照（**注意：含真实摄像头密码的 `logs/rtsp-local.yaml` 切勿外传**）。
