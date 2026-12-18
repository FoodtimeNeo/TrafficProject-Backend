// ---------------- yolobase (:8080) ----------------
export type StreamState = 'connecting' | 'online' | 'reconnecting' | 'offline' | 'stopped' | 'unknown'

export interface PipelineMetrics {
  running: boolean
  backend: string
  model_name: string
  imgsz: number
  precision: string
  num_streams: number
  batch_size: number
  total_fps: number
  per_stream_fps: number
  gpu_detect_fps: number
  batches_per_sec: number
  avg_batch_fill: number
  total_frames_processed: number
  total_detections: number
  preprocess_ms: number
  forward_ms: number
  nms_ms: number
  track_kinematics_ms: number
  plugin_ms: number
  cycle_ms: number
  frame_age_p95_ms: number
  gpu_name: string
  gpu_vram_alloc_mb: number
  gpu_vram_reserved_mb: number
  cuda_graph_active: boolean
  use_native: boolean
  ingest_decoder: string
  detect_stride: number
}

export interface StreamSummary {
  slot: number
  stream_id: string
  name: string
  state: StreamState
  decoder: string | null
  source_fps: number
  frames_processed: number
  reconnects: number
  infer_fps: number
  detections: number
  tracks: number
  total_ids: number
  avg_speed_kmh: number
  flow_per_min: number
}

export interface DetBox {
  track_id: number
  class_id: number
  class_name: string
  confidence: number
  bbox: [number, number, number, number]
  bbox_norm: [number, number, number, number]
  speed: number
  accel: number
}

export interface StreamSnapshot {
  stream_id: string
  frame_id: number
  timestamp_ms: number
  frame_width: number
  frame_height: number
  vehicle_count: number
  class_counts: Record<string, number>
  entry_count: number
  exit_count: number
  flow_per_min: number
  avg_speed_kmh: number
  max_speed_kmh: number
  boxes: DetBox[]
}

// ---------------- real-time surrogate-safety risk ----------------
export type RiskLevel = 'normal' | 'busy' | 'risk' | 'danger'

export interface RiskConflict {
  follower_id: number
  leader_id: number
  ttc_s: number
  drac_mps2: number
  closing_speed_mps: number
  space_headway_m: number
  last_seen_s: number
  samples: number
}

export interface StreamRisk {
  stream_id: string
  risk_score: number
  risk_level: RiskLevel
  conflict_count: number
  active_conflict_count: number
  window_sec: number
  step_sec: number
  min_ttc_s: number | null
  max_drac_mps2: number | null
  track_count: number
  conflicts: RiskConflict[]
  timestamp_s: number
  updated_wall_s: number | null
  stale: boolean
  calibration_version: string
  definition: string
  source: string
}

export interface PredictionWindow {
  cumulative_vehicle_count: number
  avg_speed_kmh: number
  sample_count: number
}

export interface TelemetryMessage {
  metrics: PipelineMetrics
  streams: StreamSummary[]
  history: { t: number; total_fps: number; per_stream_fps: number; cycle_ms: number }[]
  boxes: Record<string, StreamSnapshot>
  risks?: Record<string, StreamRisk>
  work_orders_rev?: number | null
}

// ---------------- work orders ----------------
export type WOType =
  | 'vehicle_fire'
  | 'collision'
  | 'congestion'
  | 'stopped_vehicle'
  | 'wrong_way'
  | 'road_debris'
  | 'pedestrian_intrusion'
  | 'stream_fault'
  | 'manual'
export type WOLevel = 'high' | 'medium' | 'low'
export type WOStatus = 'pending' | 'processing' | 'resolved' | 'closed'
export type WOSource = 'sandbox_event' | 'stream_monitor' | 'manual'

export interface WOTimelineEntry {
  t: number
  action: string
  by: string
  note: string
}

export interface WorkOrder {
  id: string
  type: WOType
  level: WOLevel
  status: WOStatus
  source: WOSource
  title: string
  description: string
  camera_id: string | null
  road_id: string | null
  assignee: string
  event_ref: string | null
  created_at: number
  updated_at: number
  resolved_at: number | null
  timeline: WOTimelineEntry[]
}

export interface WorkOrderList {
  items: WorkOrder[]
  total: number
  rev: number
}

export interface WorkOrderStats {
  by_status: Record<WOStatus, number>
  by_type: Partial<Record<WOType, number>>
  open_by_level: Record<WOLevel, number>
  hourly_created: number[]
  hourly_start_ms: number
  created_today: number
  resolved_today: number
  avg_resolve_s: number | null
  rev: number
}

// ---------------- sandbox (:8000) / road_network.json ----------------
export type Vec3 = [number, number, number]
export type Zone = 'north' | 'tunnel' | 'south' | 'urban'

export interface CameraMeta {
  id: string
  code: string
  index: number
  zone: Zone
  name: string
  primary_road: string
  blueprint_xy: [number, number]
  yaw_bp_deg: number
  hfov_deg: number
  range_m: number
}

export interface RoadMeta {
  id: string
  name: string
  type: string
  lanes_per_dir: number
  lane_width: number
  speed_limit_kmh: number
  bidirectional: boolean
  from_node: string
  to_node: string
  length_m: number
  points: Vec3[]
}

export interface NodeMeta {
  id: string
  name: string
  kind: string
  position: Vec3
}

export interface SignalConfig {
  node_id: string
  mode: string
  cycle_s: number
}

export interface RoadNetwork {
  name: string
  dimensions_m: [number, number]
  nodes: NodeMeta[]
  roads: RoadMeta[]
  signals: SignalConfig[]
  cameras: CameraMeta[]
  environment: {
    bounds_m: { x_min: number; x_max: number; z_min: number; z_max: number }
    river: { center_x: number; half_width: number; wave_amp_x: number }
    mountain: { center_godot: Vec3; radius_x: number; radius_z: number }
    building_blocks: { bp_rect: [number, number, number, number]; floors: number; style: number }[]
    parks: [number, number, number, number][]
  }
}

export interface CameraFlow {
  cam_id: string
  vehicles_in_view: number
  avg_speed_kmh: number
  occupancy_pct: number
  flow_veh_per_min: number
}

export interface SandboxEvent {
  event_id: string
  type: string
  subtype?: string
  target_camera: string
  segment_id?: string
  description: string
  blueprint_xy: [number, number]
  started_at_sim_s: number
  duration_s: number
  visible_cameras: string[]
}

export interface VehicleDot {
  id: number
  type: string
  x: number
  y_bp: number
  speed_kmh: number
  anomaly: boolean
}

export interface SignalLive {
  mode: string
  phase: 'NS_STRAIGHT' | 'NS_LEFT' | 'EW_STRAIGHT' | 'EW_LEFT' | string
  sub_state: 'green' | 'yellow' | 'red' | string
  remaining_s: number
  box_occupancy?: number
  queues?: { ns_straight: number; ns_left: number; ew_straight: number; ew_left: number }
}

export interface SandboxState {
  godot_connected: boolean
  frame_bus_connected: boolean
  telemetry: {
    fps: number
    environment?: { time_of_day: number; weather: string; auto_cycle: boolean }
    traffic: {
      sim_time_s?: number
      active_vehicles: number
      avg_network_speed_kmh: number
      traffic_density?: number
      signals?: Record<string, SignalLive>
      camera_flows: Record<string, CameraFlow>
      vehicles: VehicleDot[]
    }
    active_events: SandboxEvent[]
  }
}
