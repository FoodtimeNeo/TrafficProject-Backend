"""Unified Road Detection Training Suite:
  1. Standard / NWD-enhanced training (CIoU + Normalized Wasserstein Distance for far tiny vehicles)
  2. Teacher -> Student Knowledge Distillation (Channel-wise KD on neck P3/P4/P5 + output alignment)
  3. INT8 Quantization-Aware Training (QAT via NVIDIA ModelOpt + Ultralytics quantize=8)
  4. One-click TensorRT 11 FP16 / INT8 export directly into YoLoEx's models/cache/

Examples:
  # A. Train YOLO11m with NWD small-object loss + road-tuned augmentations
  python training/train_road.py --mode nwd --model models/yolo11m.pt --data training/road_dataset.yaml --epochs 100 --nwd-weight 0.5

  # B. Distill trained YOLO11l teacher into fast YOLO11s/11m student (CWD feature distillation)
  python training/train_road.py --mode distill --teacher runs/road_11l/weights/best.pt --model yolo11s.pt --data training/road_dataset.yaml --epochs 80

  # C. Fine-tune converged weights with 10-epoch INT8 QAT (ModelOpt)
  python training/train_road.py --mode qat --model runs/road_11m/weights/best.pt --data training/road_dataset.yaml --epochs 10

  # D. Export trained .pt to YoLoEx TensorRT 11 FP16 or INT8 engine
  python training/train_road.py --mode export_trt --model models/yolo11m.pt --precision int8 --imgsz 640 --batch 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.nwd_loss import patch_ultralytics_bbox_loss_with_nwd


class ChannelWiseKDLoss(nn.Module):
    """Channel-wise Knowledge Distillation (CWD, ICCV 2021) for dense object detection.

    Normalizes each channel spatially via softmax(feat / T) and minimizes KL divergence
    so large background road regions never drown out foreground vehicle activations.
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.tau = temperature

    def forward(self, s_feat: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
        if s_feat.shape[2:] != t_feat.shape[2:]:
            s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False)
        B, C, H, W = s_feat.shape
        # Project channel count if student & teacher widths differ (e.g. 11l -> 11s)
        if s_feat.shape[1] != t_feat.shape[1]:
            # Parameter-free channel pooling / interpolation along C dimension for clean zero-overhead alignment
            s_flat = s_feat.flatten(2).transpose(1, 2)  # (B, HW, Cs)
            s_proj = F.interpolate(s_flat, size=t_feat.shape[1], mode="linear", align_corners=False).transpose(1, 2)
            s_logits = s_proj / self.tau
        else:
            s_logits = s_feat.flatten(2) / self.tau
        t_logits = t_feat.flatten(2).detach() / self.tau

        t_prob = F.softmax(t_logits, dim=-1)
        s_log_prob = F.log_softmax(s_logits, dim=-1)
        loss = F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (self.tau ** 2) / max(1, t_feat.shape[1])
        return loss


def build_distill_trainer(teacher_weights: str, kd_weight: float = 1.5, temperature: float = 4.0):
    """Create a DetectionTrainer subclass that attaches CWD feature hooks to the Detect head inputs."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class CWDDistillTrainer(DetectionTrainer):
        def setup_model(self):
            ckpt = super().setup_model()
            t_wrapper = YOLO(teacher_weights)
            self._teacher = t_wrapper.model.to(self.device).float().eval()
            for p in self._teacher.parameters():
                p.requires_grad = False
            self._cwd = ChannelWiseKDLoss(temperature=temperature).to(self.device)
            self._kd_weight = kd_weight
            self._t_feats: list[torch.Tensor] = []
            self._s_feats: list[torch.Tensor] = []

            # Hook inputs to the final Detect head (P3, P4, P5 multi-scale neck features)
            self._teacher.model[-1].register_forward_pre_hook(self._capture_t)
            self.model.model[-1].register_forward_pre_hook(self._capture_s)
            return ckpt

        def _capture_t(self, _mod, inputs):
            x = inputs[0]
            self._t_feats = list(x) if isinstance(x, (list, tuple)) else [x]

        def _capture_s(self, _mod, inputs):
            x = inputs[0]
            self._s_feats = list(x) if isinstance(x, (list, tuple)) else [x]

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            self._last_imgs = batch["img"]
            return batch

        def get_loss(self, batch):
            loss, loss_items = self.model(batch)
            if self._s_feats and hasattr(self, "_last_imgs"):
                with torch.no_grad():
                    self._t_feats = []
                    _ = self._teacher(self._last_imgs.float())
                if len(self._t_feats) == len(self._s_feats):
                    kd_loss = sum(
                        self._cwd(sf.float(), tf.float()) for sf, tf in zip(self._s_feats, self._t_feats)
                    ) / len(self._s_feats)
                    loss = loss + self._kd_weight * kd_loss
            self._s_feats = []
            return loss, loss_items

    return CWDDistillTrainer


def run_training(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    # Road-monitoring tuned defaults (better distant small-vehicle recall & RTSP robustness)
    road_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=args.workers,
        project=args.project,
        name=args.name,
        cos_lr=True,
        close_mosaic=min(15, max(5, args.epochs // 5)),
        copy_paste=0.15,
        mosaic=0.8,
        mixup=0.05,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,  # Robust to daytime glare / night / cloudy road shifts
        degrees=3.0,  # Fixed cameras have minimal roll
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        patience=30,
    )

    if args.mode in ("standard", "nwd"):
        if args.mode == "nwd" and args.nwd_weight > 0:
            patch_ultralytics_bbox_loss_with_nwd(nwd_weight=args.nwd_weight, constant=args.nwd_constant)
            print(f"[NWD] Enabled hybrid CIoU + NWD loss (weight={args.nwd_weight}, C={args.nwd_constant})")
        model = YOLO(args.model)
        model.train(**road_kwargs)

    elif args.mode == "distill":
        if not args.teacher:
            raise ValueError("--teacher is required in distill mode")
        if args.nwd_weight > 0:
            patch_ultralytics_bbox_loss_with_nwd(nwd_weight=args.nwd_weight, constant=args.nwd_constant)
        trainer_cls = build_distill_trainer(args.teacher, kd_weight=args.kd_weight, temperature=args.kd_temp)
        overrides = {**road_kwargs, "model": args.model}
        trainer = trainer_cls(overrides=overrides)
        trainer.train()

    elif args.mode == "qat":
        # Quantization-Aware Training (ModelOpt INT8 via Ultralytics quantize=8)
        model = YOLO(args.model)
        qat_kwargs = {
            **road_kwargs,
            "epochs": args.epochs,
            "lr0": 1e-4,  # Low LR for QAT fine-tuning on converged weights
            "mosaic": 0.0,
            "close_mosaic": 0,
            "quantize": 8,
        }
        print("[QAT] Starting INT8 Quantization-Aware fine-tuning via NVIDIA ModelOpt...")
        model.train(**qat_kwargs)

    elif args.mode == "export_trt":
        from yolobase.inference import TensorRTEngine

        eng = TensorRTEngine(
            args.model,
            cache_dir=str(ROOT / "models" / "cache"),
            imgsz=args.imgsz,
            precision=args.precision,
            max_batch=args.batch,
            calib_dir=args.calib_dir,
            calib_images=args.calib_images,
        )
        eng.warmup(batch_size=args.batch)
        print(f"[Export] TensorRT {args.precision.upper()} engine ready: {eng.engine_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YoLoEx Road Detection Training, NWD, Distillation & QAT Suite")
    parser.add_argument("--mode", choices=["standard", "nwd", "distill", "qat", "export_trt"], required=True)
    parser.add_argument("--model", type=str, default="models/yolo11m.pt", help="Student or base .pt model")
    parser.add_argument("--teacher", type=str, default="", help="Teacher .pt model for --mode distill")
    parser.add_argument("--data", type=str, default="training/road_dataset.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=str, default="runs/road")
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--nwd-weight", type=float, default=0.5, help="Blend ratio for NWD loss (0 disables)")
    parser.add_argument("--nwd-constant", type=float, default=2.0, help="NWD constant in stride-normalized coords")
    parser.add_argument("--kd-weight", type=float, default=1.5, help="CWD distillation loss weight")
    parser.add_argument("--kd-temp", type=float, default=4.0, help="CWD distillation temperature")
    parser.add_argument("--precision", choices=["fp16", "int8", "fp32"], default="int8")
    parser.add_argument("--calib-dir", type=str, default="", help="Calibration image folder for INT8 PTQ")
    parser.add_argument("--calib-images", type=int, default=128)
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
