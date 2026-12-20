"""Typed configuration loader for YoLoEx."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class InferenceConfig(BaseModel):
    backend: str = "tensorrt"  # "pytorch_fast" | "tensorrt" | "ultralytics"
    model_path: str = "models/yolo11n.pt"
    imgsz: int = 640
    half: bool = True
    # Precision for TensorRT: "fp16" | "int8" | "fp32"
    precision: str = "fp16"
    use_cuda_graph: bool = True
    fused_preprocess: bool = True
    overlap_postprocess: bool = True
    # Detect every K frames per stream; intermediate frames use C++20 Kalman predict_only()
    detect_stride: int = 1
    # Reducto-style adaptive motion gating: relax stride on empty/static cameras to save GPU power
    adaptive_stride: bool = True
    idle_detect_stride: int = 4
    idle_motion_thresh: float = 2.0
    # Optional normalized road ROI [x1, y1, x2, y2] in [0, 1] cropped on GPU before resize
    roi: list[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    # Optional folder of calibration images for TensorRT INT8 PTQ (falls back to synthetic traffic)
    calib_dir: str = ""
    calib_images: int = 64
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 100
    batch_size: int = 30
    batch_collect_ms: float = 8.0
    engine_cache_dir: str = "models/cache"
    class_filter: list[int] = Field(default_factory=list)


class NativeConfig(BaseModel):
    enabled: bool = True
    post_workers: int = Field(default=4, ge=1)


class TrackingConfig(BaseModel):
    track_high_thresh: float = 0.45
    track_low_thresh: float = 0.15
    new_track_thresh: float = 0.50
    track_buffer: int = 30
    match_thresh: float = 0.80
    frame_rate: int = 30


class AnalyticsConfig(BaseModel):
    pixel_to_meter: float = 0.05
    cold_start_kmh: float = 0.0
    static_speed_threshold_kmh: float = 2.0
    static_timeout_seconds: float = 2.0
    zone_margin: float = 0.15
    anchor_y_ratio: float = 0.98
    # Optional path to pre-saved static camera calibration file (JSON/YAML)
    calibration_file: str = ""
    # Optional path to pre-saved static GIS road network & camera layout JSON served via GET /api/v1/road-network
    road_network_file: str = ""


class StreamSpec(BaseModel):
    id: str
    name: str = ""
    url: str = ""
    decoder: Literal["opencv", "nvdec"] | None = None
    # Optional per-stream geometric calibration (overrides calibration_file)
    bev_matrix: list[float] | None = None
    vp_y: float | None = None
    camera_3d: dict[str, Any] | None = None
    image_points: list[list[float]] | None = None
    ground_points: list[list[float]] | None = None


class IngestConfig(BaseModel):
    decoder: Literal["opencv", "nvdec"] = "opencv"
    mode: str = "synthetic_traffic"  # "synthetic_traffic" | "rtsp" | "video_file"
    num_streams: int = 30
    fps: int = 30
    width: int = 640
    height: int = 480
    decoder_threads: int | None = Field(default=None, ge=1)
    streams: list[StreamSpec] = Field(default_factory=list)


class PreviewConfig(BaseModel):
    jpeg_quality: int = 75
    max_fps: int = 20


class DatabaseConfig(BaseModel):
    path: str = "data/traffic.db"
    session_ttl_seconds: int = Field(default=86400, ge=60, le=30 * 86400)
    order_img_dir: str = "data/orderImg"


class VlmConfig(BaseModel):
    """OpenAI-compatible multimodal VLM incident detection (pure multi-frame images)."""

    enabled: bool = False
    url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model_name: str = ""
    interval_s: float = Field(default=5.0, ge=1.0, le=300.0)
    max_concurrency: int = Field(default=10, ge=1, le=64)
    frame_buffer_size: int = Field(default=5, ge=1, le=12)
    min_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    consecutive_normal_threshold: int = Field(default=10, ge=1, le=100)
    jpeg_quality: int = Field(default=85, ge=30, le=100)
    timeout_s: float = Field(default=60.0, ge=5.0, le=300.0)
    detect_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    verify_enabled: bool = True
    verify_temperature: float = Field(default=0.05, ge=0.0, le=2.0)


class HybridCVConfig(BaseModel):
    """Traditional CV (Selective BG + BEV Geometry) + Optional Low-Freq Transformer Auditor."""

    enabled: bool = False
    soft_conf_threshold: float = 0.12
    bg_alpha: float = 0.02
    fg_diff_thresh: float = 20.0
    enable_blob_rescue: bool = False
    enable_3d_size_prior: bool = True
    max_car_phys_height_m: float = 2.65
    max_car_phys_area_m2: float = 11.5
    car_class_id: int = 1
    bus_class_id: int = 2
    truck_class_id: int = 3
    transformer_audit_enabled: bool = False
    transformer_model_path: str = ""
    transformer_device: str = "cpu"  # "cpu" (system RAM, 0 MB VRAM) | "cuda" (VRAM FP16) | "auto"
    transformer_interval_s: float = 1.0
    transformer_conf_threshold: float = 0.35


class AppConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    native: NativeConfig = Field(default_factory=NativeConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    preview: PreviewConfig = Field(default_factory=PreviewConfig)
    hybrid_cv: HybridCVConfig = Field(default_factory=HybridCVConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    vlm: VlmConfig = Field(default_factory=VlmConfig)

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (BASE_DIR / p)


def _load_dotenv_if_present(env_path: Path) -> None:
    """Populate unset environment variables from a local .env file without extra deps."""
    if not env_path.is_file():
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            os.environ.setdefault(key, val)


def load_config(path: Path | str | None = None) -> AppConfig:
    _load_dotenv_if_present(BASE_DIR / ".env")
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return AppConfig()
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return AppConfig(**raw)
