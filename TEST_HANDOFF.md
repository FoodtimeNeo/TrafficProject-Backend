# YoLoEx 30 路道路检测现场测试交接

**本轮先跑两组：960 合成源、同尺寸现场录像。** 两组都在本机 RTX 4070 Laptop 8 GB 上进行，保持已开放的功耗设置。目的是复核 30 路同时逐帧检测时，融合预处理能提升多少，以及加上视频解码后最慢一路还能达到多少 FPS。有摄像头接入条件时，再采集真实 RTSP 的指标。

现场已报告 **30 路平均约 15 FPS/路**，相当于总计约 450 帧/秒。已知最低要求是 **30 路并发**；请在回传时补上业务期望的每路检测 FPS，以及是否有单路最低要求。举例，若每路均需 30 FPS，则整机需处理 900 帧/秒。

## 1. 准备环境和日志

在项目使用的 Python 环境打开 PowerShell。接电、保持同一性能模式，各组依次运行。测速时关闭本项目的其他推理实例和视频预览，避免共享 GPU 或额外 JPEG 编码影响对照。

```powershell
Set-Location '<项目根目录>'
$run = Join-Path $PWD ('logs\road-test-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $run | Out-Null
$run
python -c "import sys, torch, tensorrt, cupy, cv2; print(sys.version); print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'TensorRT', tensorrt.__version__, 'CuPy', cupy.__version__, 'OpenCV', cv2.__version__)" 2>&1 | Tee-Object "$run\env.txt"
```

另开一个 PowerShell 窗口，粘贴上面打印的日志目录。让采样贯穿所有速度测试，结束时在采样窗口按 `Ctrl+C`。功耗看负载期间的实际瓦数。

```powershell
$run = Read-Host '粘贴本次日志目录的完整路径'
nvidia-smi --query-gpu=timestamp,name,driver_version,power.draw,temperature.gpu,utilization.gpu,clocks.gr,memory.used --format=csv -l 1 -f "$run\gpu.csv"
```

## 2. 先跑 960 合成源和现场录像

回到第一个窗口。压测脚本自动选用道路八类 `train/runs/road_26m_nwd/weights/best.pt`、TensorRT INT8、30 路、批大小 30、全图检测、`detect_stride=1`。以下两组固定阈值 0.25，送入管线的画面为 1280×720，网络实际输入为 960×544。[压测脚本](scripts/benchmark_road_preprocess.py)

**① 合成源。** 先复现同机基线，包含取帧、推理、跟踪和业务统计。

```powershell
python -u scripts/benchmark_road_preprocess.py --width 1280 --height 720 --imgsz 960 --conf 0.25 --seconds 30 2>&1 | Tee-Object "$run\01-synthetic-960.txt"
```

**② 现场录像。** 优先选代表部署环境的原始摄像头录像，记录编码、原始宽高和标称 FPS。脚本会用 30 个独立解码器循环播放同一个本地文件。若录像是 1080p，此命令会先把解码后的画面缩放到 720p 再检测；在回传中保留这两个尺寸。手头只有合成源时，先回传第一组即可。

```powershell
$video = (Get-Item -LiteralPath (Read-Host '输入现场录像的完整路径，无需加引号')).FullName
python -u scripts/benchmark_road_preprocess.py --video "$video" --width 1280 --height 720 --imgsz 960 --conf 0.25 --seconds 30 2>&1 | Tee-Object "$run\02-video-960.txt"
```

**怎样读输出。** 每组依次打印 `stock → fused → fused → stock`，每行独立计时 30 秒。`stock` 使用原预处理，`fused` 把缩放、颜色转换、归一化和填充合并到一个 CUDA 核。保留四行原始输出，以及前面的图像数、最大输入误差、引擎文件名和 CUDA Graph 状态。

| 输出 | 用途 |
|---|---|
| `total FPS`、`/cam` | 整机吞吐和每路平均真实检测帧率 |
| `slowest` | 该窗口中最慢一路的 FPS；用它核对单路目标 |
| `mean batch cycle` | 管线近期平均批处理耗时，单位 ms；摄像头到结果的端到端延迟需另测 |
| `maximum network-input error` | 检查两种实现输入张量的一致性；同机曾在 272 张图上测得 0 |

测速脚本会在某一路整个窗口都没有推理结果时报告错误。遇到输入校验、引擎加载或零结果错误，保留完整报错和已完成的窗口，仍可回传定位。

## 3. 对照上次实测

以下数值来自 2026-11-28 本机解除功耗限制后的短窗口，均为 **30 路平均 FPS/路**。现场录像的画面密度、编码和功耗会影响结果。两行 960 测试曾分别使用合成源、由道路测试图生成的 H.264 短片。

| 来源与输入 | 原预处理 | 融合预处理 |
|---|---:|---:|
| 合成源 640×480 → 网络 640×480 | 26.0 | 27.9 |
| 合成源 1280×720 → 网络 960×544 | 12.5 | 14.8–14.9 |
| 30 个 H.264 解码会话，1280×720 → 网络 960×544 | 11.8 | 13.6 |

如需定位 960 结果与上次的差距，可补跑历史 640 合成源基线。该组同时改变了入流尺寸和网络输入尺寸。

```powershell
python -u scripts/benchmark_road_preprocess.py --width 640 --height 480 --imgsz 640 --conf 0.25 --seconds 30 2>&1 | Tee-Object "$run\03-synthetic-640.txt"
```

## 4. 有真实 RTSP 时定位 15 FPS 出现在哪一段

优先采集原来出现 15 FPS 的那套服务，并记下模型、阈值、`imgsz`、接入宽高、`fused_preprocess_active` 和功耗模式。待文件压测结束后再测现场服务，避免争用同一块显卡。

如果需要单独起服务，复制项目根目录的 `config.yaml` 为本地 `logs\rtsp-local.yaml`。将 `ingest.mode` 改为 `rtsp`，填写 30 条真实的 `ingest.streams`（每条含唯一 `id` 和 `url`），设置 `num_streams=30` 及现场接入宽高、FPS。要与第 2 节对照，同时设定相同的道路权重、`backend=tensorrt`、`precision=int8`、`imgsz=960`、`batch_size=30`、`detect_stride=1`、`conf_threshold=0.25`、`calib_dir=train/datasets/road_8cls/images/val`。默认配置会启动合成源。已有现场服务可直接使用其指标地址。

```powershell
# 仅用于启动独立的现场配置；在项目根目录的另一个窗口执行
python -c "import uvicorn; from yolobase.config import load_config; from yolobase.api import create_app; uvicorn.run(create_app(load_config('logs/rtsp-local.yaml')), host='127.0.0.1', port=8081)"
```

在含有 `$run` 的第一个窗口采集约一分钟。独立实例端口为 8081，已有服务请换成其实际端口（项目默认 8080）。回传指标文件，含摄像头地址和密码的本地配置留在现场。

```powershell
$metricsUrl = 'http://127.0.0.1:8081/api/v1/metrics'
1..30 | ForEach-Object {
    $sample = Invoke-RestMethod -Uri $metricsUrl
    [pscustomobject]@{ time = (Get-Date -Format o); metrics = $sample.metrics; streams = $sample.streams } |
        ConvertTo-Json -Depth 6 -Compress | Add-Content -Encoding utf8 "$run\rtsp.jsonl"
    Start-Sleep -Seconds 2
}
```

先核对 30 个流 ID 和在线状态。在 `detect_stride=1` 时，使用同一时间窗内各路 `frames_read`、`frames_published`、`frames_processed` 的增量分别计算读帧、发布和实际检测 FPS。`frames_rate_limited` 统计接入层主动跳过的帧数。若发布接近 30 FPS 而检测只有 15 FPS，优先看批填充、GPU 推理及跟踪耗时。前端预览有独立的帧率上限。[指标接口](yolobase/api/server.py) · [RTSP 接入](yolobase/ingest/rtsp_source.py)

## 5. 小目标与误报回查

在 640×480 输入、272 张独立测试图、IoU 0.5 下，26m INT8 把阈值从 0.25 调到 0.15 后，八类总体查准率从 **83.8%** 变为 **75.8%**，小目标召回从 **34.8%** 提高到 **46.0%**。同条件 FP16 在阈值 0.25 下分别为 **75.3%** 和 **47.8%**。960 的现场阈值需要根据现场画面决定。

如需回查精度，请从同一段录像中标出几个具体时刻，优先选远端小车、遮挡或夜间场景。每例写下“录像名、时间戳、车道或画面位置、人工看到的目标、系统漏检或误报了什么”。注明看到的是检测框还是跟踪框。有标注时可对同一批帧比较 0.25 和 0.15 的漏检、误报；压测脚本的 `--conf` 只更改运行阈值，输出提供吞吐和输入一致性数据。

## 6. 回传模板

最简回传为 **两份 960 测速日志、`gpu.csv` 和下面四行**。做了 RTSP、640 或精度抽查时，再附对应记录。若现场不便传文件，可直接粘贴每组的四行原始输出。

```text
测试时间、供电/性能模式、期望每路检测 FPS（平均 / 最低）：
录像编码、原始分辨率和标称 FPS；本次接入宽高及 imgsz：
实际完成的组别；RTSP 在线路数（如有）：
观察到的掉帧、温度/功耗变化、错误或漏检样例时间戳：
```

## 7. 回传后的密集录像复测

[回传报告](HANDOFF_REPORT.md) 的本机 RTSP 回放在约一分钟内保持 30 路在线，平均每路发布 18.51 FPS、完成检测 5.13 FPS。每个满批取 30 帧，平均耗时 194.04 ms，其中跟踪与运动学占 88.07 ms。下面的对照均为本地文件回放，使用同一 26m INT8 引擎、960 输入、阈值 0.25、逐帧检测和原预处理。

| 单独调整的条件 | 原设置两次，每路 FPS | 调整后两次，每路 FPS |
|---|---|---|
| 1080p 录像缩至 720p，FFmpeg 每路解码线程从默认值改为 1 | 1.41 / 1.97 | 3.57 / 3.14 |
| 原生 720p 录像，同样限制为 1 个解码线程 | 6.07 / 5.24 | 5.16 / 5.66 |
| 原生 720p 录像，默认解码设置，跟踪从串行改为 4 个工作线程 | 6.39 / 5.59 | 7.06 / 7.06 |

每组按“原设置、调整、调整、原设置”运行，解码每窗 12 秒，跟踪每窗 15 秒。本机 FFmpeg 报告的默认线程数为每路 16。两段录像各自的前 120 帧在两种解码设置下像素完全相同。正式服务和录像压测都支持 `ingest.decoder_threads`。这轮缺少逐窗口功耗记录，解码线程选择请结合第 8 节复测。

跟踪另做了固定输入对照。从 720p 录像每隔 6 帧取一帧，缓存 120 帧检测结果，构成 90 个满批（30 路错开起始帧）。串行回放的批均耗时为 41.50–42.95 ms；2、4、8 个工作线程分别为 24.81、15.54、11.11 ms。四组输出数组（偏移量、轨迹浮点字段、ID 等整数字段、逐路汇总）在全部批次逐项一致。录像整机对照采用 4 个工作线程。当时的并行跟踪在压测脚本中验证，第 9 节记录了接入正式服务后的结果。

最终脚本另跑了一次 4 线程跟踪，按 `stock / fused / fused / stock` 顺序，原生 720p 的四个 10 秒窗口分别为 7.20 / 7.10 / 6.40 / 5.70 FPS/路。短窗口波动较大，融合预处理在这段密集录像上还未显示稳定的叠加收益。真实 RTSP 的 5.13 FPS/路仍是原服务基线。

**复现。** 在项目根目录先对相同录像运行基线，再只改一个选项。每次命令仍打印两行 `stock` 和两行 `fused`；比较接入或跟踪改动时，两边都取 `stock`。

```powershell
$clip1080 = 'logs/test_assets/vehicles-2.mp4'
$clip720 = 'logs/test_assets/vehicles-2-720p.mp4'
python -u scripts/benchmark_road_preprocess.py --video $clip1080 --seconds 30
python -u scripts/benchmark_road_preprocess.py --video $clip1080 --decoder-threads 1 --seconds 30
python -u scripts/benchmark_road_preprocess.py --video $clip720 --seconds 30
python -u scripts/benchmark_road_preprocess.py --video $clip720 --track-workers 4 --seconds 30
```

## 8. 功耗模式复核后的异常项

2026-11-28 在同一台 RTX 4070 Laptop 上复测。同一套 30 路 YOLO26m INT8 管线保持 960×544、全图、逐帧检测、阈值 0.25。每种条件独立启动管线，在所有视频源上线后预热 5 秒，再以累计完成帧数除以实测时长。文件和合成源按同一序列运行后倒序重复；合成源每窗 12 秒，文件每窗 20 秒。GPU 每秒记录实际功耗、动态执行上限、频率、温度和热降频标志。旧窗口的电源状态无法逐一追溯。

| 30 路负载 | 每路真实检测 FPS，两次测量 | 本轮解读 |
|---|---|---|
| 960 合成源，串行跟踪 | 原预处理 11.49 / 11.50；融合 13.24 / 13.33 | 融合平均提高约 16% |
| 密集 720p 文件，默认解码、原预处理 | 串行跟踪 4.75 / 5.05；4 线程 7.44 / 7.50 | 跟踪耗时从批均 88.8 降至 26.0 ms，整机吞吐提升约 53% |
| 同一 720p 文件，默认解码、4 线程跟踪 | 原预处理 7.44 / 7.50；融合 8.50 / 8.15 | 融合在这一配置上额外提高约 11%；该组合目前为压测选项 |
| 同一 720p 文件，串行跟踪、原预处理 | 默认解码 4.75 / 5.05；每路单解码线程 5.60 / 5.90 | 本轮单线程较快，与第 7 节方向不同 |
| 密集 1080p 文件缩至 720p，串行跟踪、原预处理 | 默认解码 4.05 / 1.90；每路单解码线程 2.05 / 2.10 | 默认设置自身波动超过两倍，上轮单线程约两倍的收益未稳定复现 |

文件与合成源的 16 个窗口均接电，每秒采样的 GPU 执行上限至少 115 W，最高温度 79°C，未采到 GPU 热降频标志。1080p 单线程窗口实际仅消耗约 18 W，同时执行上限在 115 W 以上。对多路解码保留默认设置，单独记录每路线程数、本地缩放和跟踪，按部署录像复测。默认输出捕获的 `python -m pytest -q` 完整通过 16 项，耗时 80.55 秒，此次未复现 Windows 异常。窗口记录（本地日志 `logs/power-retest-20261128-142209-341/windows.csv`） · 逐秒遥测（本地日志 `logs/power-retest-20261128-142209-341/telemetry.csv`） · pytest 日志（本地日志 `logs/power-retest-20261128-142209-341/pytest-default.txt`）

**本机 RTSP 读取与发布。** 使用同一密集 720p 录像，在本机回环地址建立 30 条 TCP 接入，并对每次成功的 `cap.read()` 计数。四个 20 秒窗口按串行、4 线程、4 线程、串行排列。所有窗口 30 路在线，重连计数为 0；FFmpeg 曾输出 H.264 参考帧告警。本轮验证吞吐，未逐帧验证 RTSP 图像完整性。

| 30 路 RTSP，默认解码、原预处理 | 成功读取 FPS/路 | 发布 FPS/路 | 真实检测 FPS/路 | 跟踪与运动学 ms/批 |
|---|---:|---:|---:|---:|
| 串行跟踪，两窗 | 30.00 / 30.00 | 18.28 / 18.19 | 5.55 / 5.20 | 80.22 / 92.97 |
| 4 线程跟踪，两窗 | 30.00 / 29.99 | 18.24 / 18.29 | 8.40 / 8.50 | 23.49 / 20.09 |

读取接近源流的 30 FPS，随后约 39% 的帧在接入限帧阶段被跳过。发布速度仍高于检测吞吐；仅修正限帧无法补足密集车流的检测能力。四线程使本机 RTSP 平均检测吞吐从 5.37 提至 8.45 FPS/路（约 +57%）。逐窗读取和发布计数（本地日志 `logs/power-retest-20261128-142209-341/rtsp_read.csv`） · [接入限帧实现](yolobase/ingest/rtsp_source.py)

**1080p 缩放的补充对照。** 项目启动后 OpenCV 报告的图像处理线程数为 1，它和每路 FFmpeg 解码线程是两个设置。固定默认 FFmpeg 解码、串行跟踪和原预处理，以 1、4、4、1 个 OpenCV 图像处理线程分别测得 **4.90、2.90、2.70、2.65 FPS/路**。同一批 120 帧的缩放像素逐项相同。后面三个窗口的整机 CPU 平均占用均达 98% 以上，包含恢复为 1 线程的最后一窗。这个对照没有显示增加图像处理线程能稳定提速。原始 `CV*` 是发现默认值与对照值相同后停止的预跑；用于比较的四窗为 `IMG01–IMG04`。缩放复测日志（本地日志 `logs/power-retest-20261128-142209-341/resize-1v4.txt`）

全轮有效数据为 24 个窗口、448 个逐秒样本，均为接电状态。GPU 动态执行上限为 115.0–135.6 W，最高温度 79°C，448 个样本均未记录到 GPU 热降频标志。Windows 高性能模式和 GPU 遥测无法还原 CPU 的瞬时功耗上限。整机电源方案（本地日志 `logs/power-retest-20261128-142209-341/windows-plan.txt`） · 复测驱动脚本（本地日志 `logs/power-retest-20261128-142209-341/retest.py`）

## 9. 正式服务的 30 路密集车流对照

2026-11-28，本机 RTX 4070 Laptop 8 GB，通过 MediaMTX 在回环地址建立 30 个独立 RTSP/TCP 读端，循环播放同一段密集车流 720p H.264。两组均使用修正后的发布时钟、YOLO26m 道路权重、INT8、1280×720 接入、960×544 网络输入、全图、阈值 0.25 和 `detect_stride=1`。每组重启服务，30 路全部上线后预热 5 秒，按串行、优化、优化、串行的顺序各取 20 秒。FPS 用每路累计完成检测帧数的差值计算。

| 服务设置 | 总检测 FPS | 平均每路检测 FPS | 最慢一路检测 FPS | 发布 FPS/路 | 帧延迟 P95（ms） |
|---|---:|---:|---:|---:|---:|
| 单线程跟踪、原预处理、串行，第 1 窗 | 157.48 | 5.25 | 5.25 | 29.70 | 256.14 |
| 四线程跟踪、融合预处理、重叠执行，第 2 窗 | 406.49 | 13.55 | 13.55 | 29.47 | 148.70 |
| 同一优化设置，第 3 窗 | 427.49 | 14.25 | 14.25 | 29.70 | 128.68 |
| 恢复串行对照，第 4 窗 | 164.99 | 5.50 | 5.50 | 29.77 | 228.37 |

优化组合的两窗平均为 **13.90 FPS/路**，串行两窗平均为 **5.37 FPS/路**，约 **2.59 倍**。四窗平均批量均为 30，重连计数均为 0。FFmpeg 仍报告过 H.264 参考帧告警。每个延迟值取窗口结束时最近 2048 个已处理帧，起点为本机读帧返回，终点为跟踪与插件完成。现场报告的约 15 FPS/路来自另一组输入，直接比较需要相同的摄像头和码流设置。逐窗记录（本地日志 `logs/service-opt-20261128/windows.jsonl`）

**最终代码的连续 60 秒。** 仍使用 30 路密集 720p RTSP、相同道路模型和全套优化，回放服务发送队列设为 8192。总吞吐 **400.50 检测帧/秒**，平均与最慢一路均为 **13.35 FPS**，0 次重连。每路每秒成功读取 30.002 帧，发布 29.371 帧，限帧跳过 0.632 帧。窗口结束时最近 2048 个处理帧的延迟 P95 为 **289.55 ms**，最近 30 批跟踪均值 **61.21 ms**。短窗约 129–149 ms 的延迟未在这次末段复现。60 个逐秒 GPU 样本的平均实耗为 91.4 W，执行功耗上限为 115.0–118.8 W，最高 87°C。此次遥测没有记录频率限制原因。后续需要对齐每批车辆数量、跟踪耗时和 GPU 频率，再判断延迟上升的原因。60 秒检测计数（本地日志 `logs/road-service-confirm-20261128/windows.jsonl`） · 逐秒功耗与温度（本地日志 `logs/road-service-confirm-20261128/power.jsonl`）

`python -m pytest -q -s` 完整通过 20 项，包括限帧与读帧计数、串并行跟踪输出比较、跨批顺序与停止时排空。使用默认输出捕获的首次运行再现过 Windows `0xc0000008`，堆栈停在 PyTorch 卷积，现有记录不足以归因。完整测试日志（本地日志 `logs/service-opt-20261128/pytest-no-capture.txt`）

正式服务支持三个开关。`native.post_workers=4` 将同一批中不同摄像头的状态分开处理；`inference.fused_preprocess=true` 在全图、float32 输入绑定且可用 CuPy 时将 letterbox 直接写入 TensorRT 输入；`inference.overlap_postprocess=true` 允许下一批检测与当前批跟踪及插件并行。插件按原有批次顺序接收结果，至多一批后处理在途。指标接口的 `fused_preprocess_active` 表示实际采用的路径。在 `detect_stride=1` 下，逐路比较 `frames_read`、`frames_published`、`frames_processed` 的增量，即可定位损失发生在限帧还是检测阶段。

复测时将现场 30 条 RTSP 地址放入本地配置的 `ingest.streams`，设置 `ingest.mode: rtsp`。以下命令使用本节的道路模型和检测参数，追加四个 JSON 窗口到指定文件。根目录示例配置另有通用模型和合成源，直接启动它会得到不同负载。

```powershell
python -u scripts/benchmark_road_preprocess.py --rtsp-config .\site-rtsp.yaml --compare-service --track-workers 4 --seconds 60 --output .\logs\site-service.jsonl
```

**检测一致性。** 对 272 张道路测试图，用同一份 INT8 引擎、相同输入顺序和阈值重复推理。满批 30 和末尾的 2 帧均参与比较，两种预处理的网络输入最大绝对误差为 0；4,682 次检测的坐标、分数、类别与逐帧数量也完全一致。这次比较覆盖现有模型的输出一致性。检测复核记录（本地日志 `logs/service-opt-20261128/detector-equivalence.json`）

### 1080p 主码流的解码与 GPU 缩放

另用原始 1920×1080、29.97 FPS 的 H.264 录像建立 30 路 RTSP/TCP。两种方案使用 PyAV 解复用，最后都在 GPU 上把 RGB 转为 float32 并双线性缩到 1280×720。软解使用 FFmpeg 单解码线程，在 CPU 上转 RGB，再上传 GPU。硬解使用隔离安装的 PyNvVideoCodec 2.2.4，在 GPU 上输出 RGBP，通过 DLPack 交给 PyTorch，检查解码输出与张量的数据指针一致。这个实验的终点为缩放完成，YOLO 和跟踪没有参与。[解码压测脚本](scripts/benchmark_rtsp_decode.py) · [NVIDIA 解码接口](https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-reference/decoder.html)

| 30 路，30 秒复核 | 平均完成缩放 FPS/路 | 最慢一路 FPS | 解码器利用率 | 进程 CPU（整机归一） | 整卡已用显存峰值 |
|---|---:|---:|---:|---:|---:|
| 软解、上传、GPU 缩放 | 22.35 | 20.47 | 0% | 25.1% | 2,808 MiB |
| NVDEC、GPU 缩放 | 30.24 | 28.00 | 99.8% | 2.5% | 4,673 MiB |

第一次 12 秒短窗出现 MediaMTX 读者丢帧和 NVDEC 图像错误。复核将回放服务器发送队列增至 8192，从关键帧开始解码，在全部读端收到首批帧后额外预热 5 秒。窗口 FPS 按完成帧计数，会包含窗口开始前到达的压缩包，个别读数高于 29.97。硬解把进程 CPU 占用从 25.1% 降为 2.5%，代价是整卡多用约 1.82 GiB 显存，解码器已接近满载。30 秒复核记录（本地日志 `logs/nvdec-confirm-20261128/decode.jsonl`） · 首轮 1、8、30 路记录（本地日志 `logs/service-opt-20261128/decode.jsonl`）

第 9 节测试时，正式服务使用 OpenCV 接入与 CPU BGR 帧缓存。第 10 节记录了后续 GPU 帧接入和完整检测验证。

## 10. 1080p RTSP 硬解直连 TensorRT

正式服务现在可以按摄像头选择解码器。`ingest.decoder` 指定默认值，单路 `ingest.streams[].decoder` 可选 `opencv` 或 `nvdec`。硬解路径支持本轮验证的 RTSP/TCP、8 位限幅 H.264 4:2:0、TensorRT。依赖为 PyAV、PyNvVideoCodec、与当前 CUDA 环境匹配的 CuPy。本机使用 PyAV 12.3.0、PyNvVideoCodec 2.2.4 和 cupy-cuda12x 14.2.0。项目默认配置仍选 OpenCV。

硬解器交出 NV12 的 DLPack 视图，服务在 GPU 上保存独立副本，每路留一张最新帧。组批时直接从选中的 NV12 帧计算 BGR 和面积缩放，写入 TensorRT 预处理使用的 CUDA 批缓冲。跟踪、运动学和插件仍走正式服务。只有预览请求会将对应的 GPU 图像读回 CPU。混合配置中，软件解码的 BGR 帧通过锁页内存上传到同一批。GPU 颜色转换采用本机 OpenCV/FFmpeg 软件路径的定点取整规则。[GPU 帧缓存实现](yolobase/ingest/cuda_frames.py) · [NVDEC 接入](yolobase/ingest/nvdec_source.py) · [NVIDIA 解码接口](https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-reference/decoder.html)

**同帧检测对照。** 将原始 1080p 录像无损转封装为 MPEG-TS，从同一份 H.264 数据按显示时间戳对齐，每 8 帧抽 1 帧，共 125 帧。双方均缩至 1280×720，使用同一 YOLO26m INT8 引擎、960×544 网络输入和 0.25 阈值。缩放后的所有像素完全一致，8,957 个检测的坐标、类别、顺序和分数也完全一致。其中 4,382 个 Car 框在 1280×720 坐标下的面积小于 1,024 平方像素。该项核对软硬解的结果一致性，录像没有逐车人工真值。逐帧对照结果（本地日志 `logs/nvdec-service/quality.json`） · 对照脚本（本地日志 `logs/nvdec-service/quality.py`）

**完整服务对照。** 本机 RTX 4070 Laptop 8 GB，30 个独立 RTSP/TCP 读端回放同一份 1080p H.264 录像，每窗约 42.54 秒，含跟踪和插件。软解默认线程的两窗，平均检测为 6.18 / 6.22 FPS/路；软解每路单线程为 9.02。修正显示时间戳限帧后，全硬解平均为 7.63，最慢一路 4.82，解码器平均占用 99.7%。GPU 交付帧的间隔变化大，每路只留一帧时，短时集中交付的旧帧会被覆盖。把组批等待从 8 ms 加到 32 ms 后，全硬解最慢一路降到 4.18 FPS。混合方案各取一窗，8、15、22 路硬解分别测得平均 11.12、10.10、10.99 FPS/路，最慢一路分别为 11.09、10.08、10.86。不同窗口的码流积压、解码告警和整机负载会变化，短窗不能确定最优比例。逐路与逐批记录（本地日志 `logs/nvdec-service`）

2026-11-29 又用通用入口对两份正式配置各测 85.09 秒，约为两轮完整录像。相同的单线程软解、逐帧检测设置下，仅改变 22 路的解码器，8 路继续软解。

| 30 路 1080p 密集车流 | 平均检测 FPS/路 | 最慢路检测 FPS | 全窗帧延迟 P95 | 进程 CPU | 整卡显存峰值 |
|---|---:|---:|---:|---:|---:|
| 30 路 OpenCV，每路单解码线程 | 9.32 | 9.21 | 314 ms | 78.9% | 3,003 MiB |
| 22 路 NVDEC、8 路 OpenCV | 11.77 | 11.64 | 202 ms | 36.6% | 4,919 MiB |

两窗均有 30 路完成检测、结束时在线，窗口内重连为 0。混合窗总计 353.09 检测 FPS，解码器平均占用 89.6%。整个回放期间服务端记录过慢读端丢帧告警，不能从零次重连推断无丢帧。该录像完整服务的最慢路提升约 26%，仅适用于本机本轮对照。逐像素与检测一致性使用离线对齐样本独立验证。全窗口逐路结果（本地日志 `logs/portable-deploy/deployment.jsonl`） · 回放服务日志（本地日志 `logs/portable-deploy/mediamtx.txt`） · 目标机输入校验实测（本地日志 `logs/portable-deploy/color-check.json`）

## 11. 在部署机器选择优化项

先用目标机器的实际模型、码流和推理后端测基线。固定权重、推理精度、输入尺寸、置信阈值、ROI、跳帧策略和摄像头列表，一轮只改变一项。首选验收指标是全部 30 路在线时的**最慢一路实际检测 FPS**，同时查看每路读帧、发布帧、重连、整窗 P95 延迟和资源余量。P95 从解码交付后的本机时间戳算到业务插件完成，包含仅做跟踪预测的帧。摄像头采集、传输和解码前排队的延迟需用源端时间戳另测。

| 目标机上的现象 | 下一组对照 |
|---|---|
| 多路软解时 CPU 饱和，读帧低于源帧率 | 用相同录像对照默认解码线程和每路单线程。支持硬解的机器再逐步增加硬解路数，记录最慢路和解码器占用 |
| 读帧接近标称帧率，发布帧明显偏少 | 对照源时间戳、输入限帧和突发到达情况 |
| 发布充足，部分摄像头的检测 FPS 落后 | 看单路帧间隔、批量填充和等待时间，同时比较 P95，确认增加组批等待能否改善最慢路 |
| 密集车流时跟踪耗时上升 | 对照跟踪工作线程数以及后处理重叠开关，按相同录像复核轨迹 ID 和输出顺序 |
| 解码和跟踪有余量，推理吞吐成为瓶颈 | 在相同输入与精度下测目标后端的批量、预处理与内存复制。更改量化或尺寸时另做带标注的小目标精度回归 |

**复测入口。** 准备基线和候选两份标准服务 YAML。顺序传入配置文件，脚本每轮重启服务，等待所有配置路均完成推理，重复轮次倒序执行。它不会修改原始配置。结果包含每路读帧、发布、实际检测和处理 FPS，窗口内重连数、全窗口帧延迟 P95、进程 CPU。可用时采样整卡显存、解码器利用率，缺失指标记为 `null`。分数或路数不同时应单独解读，排除掉线、热降频和码流告警后比较。对于内容差异大的摄像头，换一组硬解分配再复测。

```sh
python scripts/benchmark_deployment.py site-baseline.yaml site-candidate.yaml --seconds 120 --repeats 2 --output deployment.jsonl
```

OpenCV + PyTorch 可用公共依赖清单 `requirements-base.txt` 起步，按机器选择合适的 Torch 构建。TensorRT、NVDEC 和 CuPy 按需配置，TensorRT 引擎在目标环境按权重与输入形状生成。CPU 功能测试在本机关闭 CUDA、关闭原生扩展后跑通了两路 PyTorch，`detect_stride=2` 时实际检测约 5 FPS/路，处理约 10 FPS/路。它验证了入口和计数口径。[通用压测入口](scripts/benchmark_deployment.py) · CPU 验证记录（本地日志 `logs/portable-deploy/cpu.jsonl`）

**输入一致性。** 在要启用 NVDEC 的机器上用包含远处小车的代表性 H.264 录像运行以下命令。工具按显示时间对齐软件与硬件解码，报告最终接入图像的最大像素差、平均像素差和差异值数量。结果受目标机器的 OpenCV/FFmpeg 构建与码流色彩范围影响。出现差异时用同帧检测和带标注小目标评估决定能否接受。

```sh
python scripts/check_nvdec_frames.py --config site-candidate.yaml --clip representative.mp4 --frames 60 --every 5
```
