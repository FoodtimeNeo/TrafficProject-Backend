# YoLoEx 道路 8 类检测：数据收集 → 质量把关 → 多架构训练与可迁移蒸馏 → 评测部署 SOP

所有本地数据集、缓存与训练/评测产物统一存放在 `F:\20570\YoLoEx\train\`（已加入 `.gitignore`，不污染代码仓库）。

## 1. 统一 8 类标准与“人车一体”标注规范（`training/taxonomy.py`）

| ID | 类别 | 覆盖范围与标注边界 |
|---|---|---|
| `0` | `Person` | **仅限步行/站立行人**（骑行者自动与两/三轮车融合，避免框冲突与误判） |
| `1` | `Car` | 轿车、SUV、出租车、普通警车 |
| `2` | `Van` | 面包车、MPV、轻客、皮卡、救护车 |
| `3` | `Bus` | 公交车、大巴、校车 |
| `4` | `Truck` | 厢式货车、重卡、渣土车、消防车、洒水车、工程车 |
| `5` | `MotorBike` | 摩托车、电动车、踏板车（**骑行者 + 车辆合并为一个整体框**） |
| `6` | `Bike` | 自行车、共享单车（**骑行者 + 车辆合并为一个整体框**） |
| `7` | `Tricycle` | 快递三轮车、电动/棚顶/货运三轮车（**骑行者 + 车辆合并为一个整体框**） |

## 2. 多源数据收集（道路场景 + 独立多车型车辆混合训练）
```powershell
# 2a. 道路场景：BDD100K 多天气/夜间 + VisDrone 中国路侧 8 类全覆盖
python training/collect_dataset.py `
  --out train/raw/staging `
  --bdd-target 2600 `
  --visdrone-target 2400

# 2b. 独立多车型/多颜色/多结构车辆特写：Stanford Cars (196车型: Car>650 + Van/Pickup 200) + RF100 Bus/Truck (500)
python training/collect_vehicles.py `
  --out train/raw/staging `
  --car-target 650 `
  --van-target 200 `
  --rf-target 500
```
- 道路场景提供复杂遮挡、多天气（雨/雪/雾/阴/晴）、夜间光照与远端小目标上下文
- 独立车辆特写覆盖 165 种轿车/SUV/两厢/跑车型号、31 种面包车/皮卡型号以及多尺寸客车/货车结构，显著增强类内泛化、降低 `Car / Van / Truck / Bus` 类间混淆
- 自动执行 **Rider + Vehicle 几何融合**，并清理车窗内驾驶员误标

## 3. 两阶段图像质量、夜间可见度与大模型语义标注核验（丢弃低质/自动补标）
```powershell
python training/label_verifier.py `
  --staging train/raw/staging `
  --out train/datasets/road_8cls `
  --teacher models/yolo11l.pt
```
全量核验流程：
- **阶段一（视觉与几何门控）**：过滤损坏图、低分辨率、严重运动模糊、过曝平灰、航拍蚁群异常图及 64-bit dHash 近重复泄露；过滤纯黑夜间图，仅保留**车辆清晰可见**的夜景。
- **阶段二（GPU 教师模型语义复核）**：用 `yolo11l.pt` 全量比对标注：
  - 夜间图额外要求教师可辨识出至少 1 个车辆特征，确保模型能真正学到夜间车辆表征
  - `Stanford Cars` 核验主车框 IoU，丢弃杂乱停车场图，自动补标 1~2 辆高置信度背景漏标车/行人
  - `Vehicles RF100` 自动补标原数据集缺失的 `Person / Bike / MotorBike`，丢弃框错位样本
  - `BDD100K / VisDrone` 丢弃严重漏标或框错位图，自动补标明显遗漏的高置信度前景目标（保留 `Van/Tricycle` 不被覆盖）
- 自动输出 `quality_report.json`、`slices.json` 与 `audit_samples/contact_*.jpg` 四张可视化核验拼图，便于训练前人工/视觉复核。

## 4. 自采视频半自动预标（配合 X-AnyLabeling 人工复核）
```powershell
python training/auto_label.py `
  --video D:\road_clips\cam01.mp4 `
  --images train/raw/custom/images `
  --labels train/raw/custom/labels `
  --teacher train/runs/road_11l_teacher/weights/best.pt `
  --imgsz 960
```

## 5. 多版本训练与通用可迁移 `L -> S` 蒸馏（`training/train_road.py`）
```powershell
# A. YOLO11m 基线对照
python training/train_road.py --mode standard --model models/yolo11m.pt --epochs 40 --name road_11m_base

# B. YOLO11m + NWD 远端小目标损失融合
python training/train_road.py --mode nwd --model models/yolo11m.pt --nwd-weight 0.5 --epochs 40 --name road_11m_nwd

# C. YOLO26m 原生端到端 NMS-Free 架构 + NWD
python training/train_road.py --mode yolo26 --model models/yolo26m.pt --nwd-weight 0.4 --epochs 40 --name road_26m_nwd

# D. 训练高精度 L 级教师模型（可作为后续任意项目的通用蒸馏教师）
python training/train_road.py --mode nwd --model models/yolo11l.pt --nwd-weight 0.5 --batch 8 --epochs 40 --name road_11l_teacher

# E. 通用可迁移 L -> S 蒸馏（CWD + 1x1 AlignConv，支持 11l->11s / 26l->26s / 11l->26s，推理零开销）
python training/train_road.py --mode distill `
  --teacher train/runs/road_11l_teacher/weights/best.pt `
  --model models/yolo11s.pt `
  --kd-weight 1.5 --nwd-weight 0.5 --epochs 40 --name road_11s_kd_from_11l
```

## 6. 同集多切片评测 + YoLoEx 30路实测对比
```powershell
python training/eval_compare.py `
  --model YOLO11m-Base=train/runs/road_11m_base/weights/best.pt `
  --model YOLO11m-NWD=train/runs/road_11m_nwd/weights/best.pt `
  --model YOLO26m-NWD=train/runs/road_26m_nwd/weights/best.pt `
  --model YOLO11s-KD=train/runs/road_11s_kd_from_11l/weights/best.pt `
  --split test --bench-int8
```
自动输出全量 `mAP@50 / mAP@50:95 / P / R`、8 类逐类 AP50、**白天 / 夜间 / 雨雪雾恶劣天气 / 中国路侧高视角** 切片指标，以及 **YoLoEx 30路 TensorRT FP16/INT8 实测帧率**。
