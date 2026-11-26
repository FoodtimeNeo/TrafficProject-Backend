# 道路检测重标、提精训练与量化部署 SOP

本目录提供从 **原始路侧视频 → 半自动标注清洗 → NWD 小目标提精 → 大师训小生蒸馏 → INT8 QAT 量化 → TensorRT 11 部署** 的完整闭环脚本。

## 1. 视频抽帧 + 大模型预标注（配合 X-AnyLabeling 人工复核）
```powershell
python training/auto_label.py `
  --video D:\road_clips\cam01.mp4 `
  --images datasets/road_v1/images/train `
  --labels datasets/road_v1/labels/train `
  --teacher models/yolo11m.pt `
  --imgsz 960
```
完成后用 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) 打开 `datasets/road_v1/images/train`，直接复核预标框、补齐远端小车与特殊车型即可。

## 2. 数据集质量体检与漏标挖掘
```powershell
python training/dataset_audit.py `
  --images datasets/road_v1/images/val `
  --labels datasets/road_v1/labels/val `
  --model models/yolo11m.pt
```
检查 `tiny_box_ratio`（远端小目标占比）、类别不均衡与 `suspected_missed_label_images`（高置信度漏标嫌疑图）。

## 3. 混合 NWD Loss 训练高精度教师模型（如 YOLO11l）
```powershell
python training/train_road.py `
  --mode nwd `
  --model yolo11l.pt `
  --data training/road_dataset.yaml `
  --epochs 100 --imgsz 640 --batch 16 --nwd-weight 0.5 --name road_11l_nwd
```

## 4. CWD 知识蒸馏（将 11l 精度蒸馏到高速 11s/11m）
```powershell
python training/train_road.py `
  --mode distill `
  --teacher runs/road/road_11l_nwd/weights/best.pt `
  --model yolo11s.pt `
  --data training/road_dataset.yaml `
  --epochs 80 --imgsz 640 --kd-weight 1.5 --nwd-weight 0.5 --name road_11s_kd
```

## 5. ModelOpt INT8 QAT 微调 + 一键导出 TensorRT 11 INT8 引擎
```powershell
# 5a. 10 epoch INT8 量化感知微调（精度损失 < 0.3% mAP）
python training/train_road.py `
  --mode qat `
  --model runs/road/road_11s_kd/weights/best.pt `
  --data training/road_dataset.yaml `
  --epochs 10 --imgsz 640 --name road_11s_qat

# 5b. 直接编译进 YoLoEx TensorRT 缓存
python training/train_road.py `
  --mode export_trt `
  --model runs/road/road_11s_qat/weights/best.pt `
  --precision int8 --imgsz 640 --batch 30 `
  --calib-dir datasets/road_v1/images/val
```
完成后将 `best.pt` 放入 `models/`，在 `config.yaml` 中设置 `precision: "int8"` 即可享受极限高并发吞吐。
