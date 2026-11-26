"""Unified Multi-Architecture Road Detection Training & Transferable Distillation Suite.

Supports:
  1. `standard`   - Baseline training (YOLO11m / YOLO11l / YOLO26m / YOLO26l / etc.)
  2. `nwd`        - Hybrid CIoU + Normalized Wasserstein Distance (NWD) loss for small/distant vehicles
  3. `yolo26`     - Native NMS-free End-to-End YOLO26 training (with optional NWD blending)
  4. `distill`    - Model-Agnostic Transferable Teacher -> Student Knowledge Distillation (CWD + 1x1 AlignConv):
                    Works across ANY teacher/student pair sharing 3-scale FPN neck features:
                    `YOLO11l -> YOLO11s`, `YOLO26l -> YOLO26s`, `YOLO11l -> YOLO26s`, `YOLO11l -> YOLO11m`.
                    Learnable 1x1 channel alignment adapters are trained jointly and discarded on save
                    (zero inference overhead!).
  5. `qat`        - INT8 Quantization-Aware Training via NVIDIA ModelOpt
  6. `export_trt` - Direct TensorRT 11 FP16 / INT8 engine compilation into `models/cache/`

All datasets and training artifacts default under `F:/20570/YoLoEx/train/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.nwd_loss import patch_ultralytics_bbox_loss_with_nwd


class ChannelWiseKDLoss(nn.Module):
    """Channel-wise Knowledge Distillation (CWD, ICCV 2021) for dense object detection.

    Normalizes each channel spatially via softmax(feat / T) and minimizes KL divergence,
    so large background road pixels never drown out foreground vehicle/pedestrian activations.
    """

    def __init__(self, temperature: float = 4.0):
        super().__init__()
        self.tau = float(temperature)

    def forward(self, s_feat: torch.Tensor, t_feat: torch.Tensor) -> torch.Tensor:
        if s_feat.shape[2:] != t_feat.shape[2:]:
            s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False)
        if s_feat.shape[1] != t_feat.shape[1]:
            # Fallback parameter-free channel interpolation if adapter is not supplied
            s_flat = s_feat.flatten(2).transpose(1, 2)
            s_proj = F.interpolate(s_flat, size=t_feat.shape[1], mode="linear", align_corners=False).transpose(1, 2)
            s_logits = s_proj / self.tau
        else:
            s_logits = s_feat.flatten(2) / self.tau

        t_logits = t_feat.flatten(2).detach() / self.tau
        t_prob = F.softmax(t_logits, dim=-1)
        s_log_prob = F.log_softmax(s_logits, dim=-1)
        # Normalize by channel count so loss scale is invariant across P3/P4/P5 widths
        return F.kl_div(s_log_prob, t_prob, reduction="batchmean") * (self.tau ** 2) / max(1, t_feat.shape[1])


def _probe_neck_channels(nn_model: nn.Module, imgsz: int, device: torch.device) -> list[int]:
    """Run a single no-grad dummy forward to inspect exact FPN neck channel widths entering Detect head."""
    captured: list[torch.Tensor] = []

    def _hook(_mod, inputs):
        x = inputs[0]
        captured.clear()
        captured.extend(list(x) if isinstance(x, (list, tuple)) else [x])

    handle = nn_model.model[-1].register_forward_pre_hook(_hook)
    was_training = nn_model.training
    try:
        nn_model.eval()
        with torch.no_grad():
            dummy = torch.zeros((1, 3, imgsz, imgsz), device=device, dtype=torch.float32)
            _ = nn_model(dummy)
    finally:
        handle.remove()
        if was_training:
            nn_model.train()
    return [int(f.shape[1]) for f in captured]


# Registry keyed by `id(student_model)` / `id(student_head)` so neither `copy.deepcopy(model)`
# (used by Ultralytics ModelEMA) nor `torch.save(best.pt)` ever touches teacher/trainer/dataloader objects.
_KD_MODEL_CTX: dict[int, dict] = {}
_KD_HEAD_CTX: dict[int, dict] = {}
_DETECTION_MODEL_LOSS_PATCHED = False


def _kd_capture_student_hook(mod: nn.Module, inputs) -> None:
    ctx = _KD_HEAD_CTX.get(id(mod))
    if ctx is None:
        return
    x = inputs[0]
    ctx["s_feats"] = list(x) if isinstance(x, (list, tuple)) else [x]


def _ensure_detection_model_kd_loss_patched() -> None:
    global _DETECTION_MODEL_LOSS_PATCHED
    if _DETECTION_MODEL_LOSS_PATCHED:
        return
    from ultralytics.nn.tasks import DetectionModel

    orig_loss = DetectionModel.loss

    def loss_with_optional_cwd(self, batch, preds=None):
        ctx = _KD_MODEL_CTX.get(id(self))
        if ctx is not None:
            ctx["s_feats"] = []
        loss, loss_items = orig_loss(self, batch, preds)
        if ctx is not None and self.training and ctx["s_feats"] and "img" in batch:
            imgs = batch["img"]
            teacher = ctx["teacher"]
            t_feats_box = ctx["t_feats_box"]
            with torch.no_grad():
                t_feats_box.clear()
                t_in = imgs.half() if ctx["is_cuda"] else imgs.float()
                _ = teacher(t_in)
            if len(t_feats_box) == len(ctx["s_feats"]):
                kd_terms = [
                    ctx["cwd"](adapter(sf.float()), tf.float())
                    for sf, tf, adapter in zip(ctx["s_feats"], t_feats_box, ctx["adapters"])
                ]
                kd_loss = sum(kd_terms) / len(kd_terms)
                batch_scale = float(imgs.shape[0])
                loss = loss + (ctx["kd_weight"] * batch_scale) * kd_loss
                ctx["kd_steps"] += 1
                val = float(kd_loss.detach().item())
                ctx["kd_loss_ema"] = val if ctx["kd_steps"] == 1 else 0.95 * ctx["kd_loss_ema"] + 0.05 * val
            t_feats_box.clear()
            ctx["s_feats"] = []
        return loss, loss_items

    DetectionModel.loss = loss_with_optional_cwd  # type: ignore[method-assign]
    _DETECTION_MODEL_LOSS_PATCHED = True


def build_distill_trainer(
    teacher_weights: str,
    *,
    kd_weight: float = 1.5,
    temperature: float = 4.0,
    use_adapters: bool = True,
):
    """Create a generic, transferable Ultralytics DetectionTrainer with CWD + 1x1 AlignConv distillation.

    Uses class-level dispatch keyed by `id(student_model)` so `ModelEMA` (`copy.deepcopy`) and
    `torch.save(best.pt)` produce 100% pure standalone student checkpoints with zero teacher bloat.
    Supports arbitrary `Teacher -> Student` pairs (`11l -> 11s`, `26l -> 26s`, `11l -> 26s`, etc.).
    """
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    _ensure_detection_model_kd_loss_patched()

    class TransferableCWDDistillTrainer(DetectionTrainer):
        def setup_model(self):
            ckpt = super().setup_model()

            t_wrapper = YOLO(teacher_weights)
            self._teacher = t_wrapper.model.to(self.device).eval()
            for p in self._teacher.parameters():
                p.requires_grad = False

            imgsz = int(self.args.imgsz) if isinstance(self.args.imgsz, int) else int(self.args.imgsz[0])
            self.model.to(self.device)
            s_channels = _probe_neck_channels(self.model, imgsz, self.device)
            t_channels = _probe_neck_channels(self._teacher, imgsz, self.device)
            if self.device.type == "cuda":
                self._teacher.half()

            if len(s_channels) != len(t_channels):
                raise RuntimeError(
                    f"Teacher/Student FPN scale mismatch: teacher={t_channels}, student={s_channels}"
                )

            # Learnable 1x1 Conv channel alignment adapters (trained jointly, NEVER saved into student weights!)
            self._kd_adapters = nn.ModuleList()
            for sc, tc in zip(s_channels, t_channels):
                if use_adapters:
                    conv = nn.Conv2d(sc, tc, kernel_size=1, bias=False)
                    nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
                    self._kd_adapters.append(conv)
                else:
                    self._kd_adapters.append(nn.Identity())
            self._kd_adapters.to(self.device)

            self._cwd = ChannelWiseKDLoss(temperature=temperature).to(self.device)
            t_feats_box: list[torch.Tensor] = []

            def _capture_t(_mod, inputs):
                x = inputs[0]
                t_feats_box.clear()
                t_feats_box.extend(list(x) if isinstance(x, (list, tuple)) else [x])

            self._t_hook = self._teacher.model[-1].register_forward_pre_hook(_capture_t)
            self._s_hook = self.model.model[-1].register_forward_pre_hook(_kd_capture_student_hook)

            self._kd_ctx = {
                "teacher": self._teacher,
                "adapters": self._kd_adapters,
                "cwd": self._cwd,
                "kd_weight": float(kd_weight),
                "is_cuda": self.device.type == "cuda",
                "t_feats_box": t_feats_box,
                "s_feats": [],
                "kd_steps": 0,
                "kd_loss_ema": 0.0,
            }
            _KD_MODEL_CTX[id(self.model)] = self._kd_ctx
            _KD_HEAD_CTX[id(self.model.model[-1])] = self._kd_ctx

            print(
                f"[CWD-Distill] Ready: teacher={Path(teacher_weights).name} {t_channels} -> "
                f"student={self.args.model} {s_channels} (kd_weight={kd_weight}, T={temperature}, adapters={use_adapters})"
            )
            return ckpt

        def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
            opt = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
            adapter_params = [p for p in self._kd_adapters.parameters() if p.requires_grad]
            if adapter_params:
                base_lr = opt.param_groups[0]["lr"]
                opt.add_param_group({"params": adapter_params, "lr": base_lr, "weight_decay": decay})
            return opt

        def save_model(self):
            # Strip any custom pre-hooks from both model and EMA so best.pt/last.pt load cleanly anywhere
            if hasattr(self, "_s_hook") and self._s_hook is not None:
                self._s_hook.remove()
                self._s_hook = None
            if hasattr(self, "ema") and getattr(self.ema, "ema", None) is not None:
                for m in self.ema.ema.modules():
                    if getattr(m, "_forward_pre_hooks", None):
                        m._forward_pre_hooks.clear()
            try:
                return super().save_model()
            finally:
                if hasattr(self, "model") and self.model is not None:
                    self._s_hook = self.model.model[-1].register_forward_pre_hook(_kd_capture_student_hook)

        def final_eval(self):
            _KD_MODEL_CTX.pop(id(self.model), None)
            _KD_HEAD_CTX.pop(id(self.model.model[-1]), None)
            if hasattr(self, "_s_hook") and self._s_hook is not None:
                self._s_hook.remove()
                self._s_hook = None
            return super().final_eval()

    return TransferableCWDDistillTrainer


def _configure_vram_guard(vram_fraction: float) -> None:
    """Prevent Windows WDDM silent shared-RAM spillover (which causes 50-80x slowdown)
    by enforcing a hard physical GDDR6 cap so OOM triggers clean batch step-down instead."""
    if not torch.cuda.is_available():
        return
    if 0.4 <= vram_fraction < 1.0:
        try:
            torch.cuda.set_per_process_memory_fraction(float(vram_fraction), device=0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[VRAM-Guard] Capped CUDA process allocator at {vram_fraction*100:.0f}% ({total_gb*vram_fraction:.2f}/{total_gb:.2f} GB) to block WDDM spill.")
        except Exception as exc:
            print(f"[VRAM-Guard] set_per_process_memory_fraction skipped: {exc}")


def _resolve_ram_cache(cache_arg: str) -> str | bool:
    """Use RAM cache only when plenty of host memory is free; otherwise stream cleanly via OS page cache."""
    c = cache_arg.lower().strip()
    if c == "ram":
        return "ram"
    if c == "disk":
        return "disk"
    if c == "false":
        return False
    # auto: require >= 16 GB free host RAM before caching decoded tensors in RAM
    try:
        import psutil

        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        if avail_gb >= 16.0:
            print(f"[RAM-Fallback] Host RAM avail={avail_gb:.1f}GB >= 16GB -> enabling cache='ram'")
            return "ram"
        print(f"[RAM-Fallback] Host RAM avail={avail_gb:.1f}GB < 16GB -> streaming via OS page cache (cache=False)")
    except Exception:
        pass
    return False


def _run_with_oom_backoff(train_fn, kwargs: dict) -> object:
    """Run training with automatic CUDA OOM batch step-down (gradient accumulation via nbs=64 preserves accuracy)."""
    cur_batch = int(kwargs.get("batch", 8))
    while True:
        kwargs["batch"] = cur_batch
        try:
            return train_fn(kwargs)
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in msg) or ("cuda error: out of memory" in msg)
            if not is_oom or cur_batch <= 2:
                raise
            next_batch = max(2, cur_batch - 2 if cur_batch <= 10 else int(cur_batch * 0.75))
            if next_batch == cur_batch:
                next_batch = max(2, cur_batch - 1)
            print(
                f"[VRAM-Guard] OOM at batch={cur_batch}; clearing cache and stepping down to batch={next_batch} "
                f"(nbs=64 gradient accumulation preserves effective batch size)..."
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            cur_batch = next_batch


def run_training(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    _configure_vram_guard(args.vram_fraction)
    cache_mode = _resolve_ram_cache(args.cache)

    # Road-monitoring tuned defaults (day/night/weather invariance + distant small-vehicle recall)
    road_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=args.workers,
        cache=cache_mode,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        cos_lr=True,
        close_mosaic=min(10, max(3, args.epochs // 4)),
        copy_paste=args.copy_paste,
        mosaic=0.8,
        mixup=0.05,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,  # Daytime glare / overcast / clearly-visible night robustness
        degrees=3.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        patience=args.patience,
        amp=True,
        plots=True,
    )

    if args.mode in ("standard", "nwd", "yolo26"):
        if args.mode == "nwd" and args.nwd_weight > 0:
            patch_ultralytics_bbox_loss_with_nwd(nwd_weight=args.nwd_weight, constant=args.nwd_constant)
            print(f"[NWD] Enabled hybrid CIoU + NWD loss (weight={args.nwd_weight}, C={args.nwd_constant})")
        elif args.mode == "yolo26" and args.nwd_weight > 0:
            patch_ultralytics_bbox_loss_with_nwd(nwd_weight=args.nwd_weight, constant=args.nwd_constant)
            print(f"[YOLO26+NWD] Enabled NMS-Free YOLO26 with hybrid NWD (weight={args.nwd_weight}, C={args.nwd_constant})")
        else:
            print(f"[{args.mode.upper()}] Training {args.model} (NWD disabled)")
        _run_with_oom_backoff(lambda kw: YOLO(args.model).train(**kw), road_kwargs)

    elif args.mode == "distill":
        if not args.teacher:
            raise ValueError("--teacher is required in distill mode")
        if args.nwd_weight > 0:
            patch_ultralytics_bbox_loss_with_nwd(nwd_weight=args.nwd_weight, constant=args.nwd_constant)
            print(f"[Distill+NWD] Enabled hybrid NWD loss (weight={args.nwd_weight}, C={args.nwd_constant})")
        trainer_cls = build_distill_trainer(
            args.teacher,
            kd_weight=args.kd_weight,
            temperature=args.kd_temp,
            use_adapters=not args.no_adapters,
        )

        def _run_distill(kw: dict):
            tr = trainer_cls(overrides={**kw, "model": args.model})
            tr.train()
            return tr

        trainer = _run_with_oom_backoff(_run_distill, road_kwargs)

        # Persist reusable distillation recipe metadata alongside run outputs
        kd_ctx = getattr(trainer, "_kd_ctx", {})
        recipe = {
            "teacher": str(Path(args.teacher).resolve()),
            "student_init": args.model,
            "data": args.data,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "kd_weight": args.kd_weight,
            "kd_temp": args.kd_temp,
            "nwd_weight": args.nwd_weight,
            "nwd_constant": args.nwd_constant,
            "kd_loss_ema_final": round(float(kd_ctx.get("kd_loss_ema", 0.0)), 5),
            "kd_steps": int(kd_ctx.get("kd_steps", 0)),
        }
        save_dir = Path(trainer.save_dir)
        (save_dir / "distill_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        print(f"[CWD-Distill] Saved recipe to {save_dir / 'distill_recipe.json'}")

    elif args.mode == "qat":
        model = YOLO(args.model)
        qat_kwargs = {
            **road_kwargs,
            "epochs": args.epochs,
            "lr0": 1e-4,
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
    parser = argparse.ArgumentParser(description="YoLoEx Multi-Arch Road Training, NWD & Transferable Distillation")
    parser.add_argument(
        "--mode",
        choices=["standard", "nwd", "yolo26", "distill", "qat", "export_trt"],
        required=True,
    )
    parser.add_argument("--model", type=str, default="models/yolo11m.pt", help="Student or base .pt model")
    parser.add_argument("--teacher", type=str, default="", help="Teacher .pt model for --mode distill")
    parser.add_argument("--data", type=str, default=str(ROOT / "training" / "road_dataset.yaml"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--vram-fraction", type=float, default=0.78, help="Hard physical VRAM ceiling (leaves headroom for Windows DWM, blocks WDDM spill)")
    parser.add_argument("--cache", choices=["auto", "ram", "disk", "false"], default="auto", help="RAM/disk cache fallback policy")
    parser.add_argument("--project", type=str, default=str(ROOT / "train" / "runs"))
    parser.add_argument("--name", type=str, default="exp")
    parser.add_argument("--exist-ok", action="store_true")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--copy-paste", type=float, default=0.10)
    parser.add_argument("--nwd-weight", type=float, default=0.0, help="Blend ratio for NWD loss (0 disables)")
    parser.add_argument("--nwd-constant", type=float, default=2.0, help="NWD constant in stride-normalized coords")
    parser.add_argument("--kd-weight", type=float, default=1.5, help="CWD distillation loss weight")
    parser.add_argument("--kd-temp", type=float, default=4.0, help="CWD distillation temperature")
    parser.add_argument("--no-adapters", action="store_true", help="Disable learnable 1x1 AlignConv adapters")
    parser.add_argument("--precision", choices=["fp16", "int8", "fp32"], default="int8")
    parser.add_argument("--calib-dir", type=str, default="", help="Calibration image folder for INT8 PTQ")
    parser.add_argument("--calib-images", type=int, default=128)
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
