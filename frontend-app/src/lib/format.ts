import type { RiskLevel, WOLevel, WOSource, WOStatus, WOType, Zone } from './types'

export type Tone = 'cyan' | 'rose' | 'amber' | 'emerald' | 'muted' | 'violet'

export const COLORS = {
  cyan: '#00D4FF',
  bright: '#7AF7FF',
  blue: '#3A8FFF',
  amber: '#FFB800',
  emerald: '#22D3A0',
  rose: '#FF4D8D',
  violet: '#7C5CFF',
  muted: '#5A7595',
  text: '#E8F4FF',
} as const

export const toneColor = (t: Tone) => (t === 'muted' ? '#8DA8C5' : t === 'cyan' ? COLORS.cyan : COLORS[t])

export const WO_TYPE_LABEL: Record<WOType, string> = {
  vehicle_fire: '车辆起火',
  collision: '交通事故',
  congestion: '交通拥堵',
  stopped_vehicle: '异常停车',
  wrong_way: '车辆逆行',
  road_debris: '道路遗撒',
  pedestrian_intrusion: '行人闯入',
  stream_fault: '视频流故障',
  manual: '人工上报',
}
export const WO_LEVEL_LABEL: Record<WOLevel, string> = { high: '高', medium: '中', low: '低' }
export const WO_LEVEL_TONE: Record<WOLevel, Tone> = { high: 'rose', medium: 'amber', low: 'cyan' }
export const WO_STATUS_LABEL: Record<WOStatus, string> = {
  pending: '待处理',
  processing: '处理中',
  resolved: '已解决',
  closed: '已关闭',
}
export const WO_STATUS_TONE: Record<WOStatus, Tone> = {
  pending: 'rose',
  processing: 'amber',
  resolved: 'emerald',
  closed: 'muted',
}
export const WO_SOURCE_LABEL: Record<WOSource, string> = {
  sandbox_event: '事件感知',
  stream_monitor: '流状态监测',
  manual: '人工',
}
export const TIMELINE_LABEL: Record<string, string> = {
  created: '创建工单',
  assigned: '分派',
  processing: '开始处理',
  pending: '退回待处理',
  resolved: '已解决',
  closed: '关闭',
  note: '备注',
  level: '调整等级',
  event_ended: '事件结束',
}

export const EVENT_LABEL: Record<string, string> = {
  vehicle_fire: '车辆起火',
  collision: '交通事故',
  congestion: '交通拥堵',
  stopped_vehicle: '异常停车',
  wrong_way: '车辆逆行',
  road_debris: '道路遗撒',
  pedestrian_intrusion: '行人闯入',
}
export const EVENT_TONE: Record<string, Tone> = {
  vehicle_fire: 'rose',
  collision: 'rose',
  congestion: 'amber',
  wrong_way: 'amber',
  pedestrian_intrusion: 'amber',
  stopped_vehicle: 'cyan',
  road_debris: 'cyan',
}

export const ZONE_LABEL: Record<Zone, string> = { north: '北快速', tunnel: '隧道', south: '南环', urban: '城区' }
export const ZONE_COLOR: Record<Zone, string> = {
  north: '#00D4FF',
  tunnel: '#FFB800',
  south: '#22D3A0',
  urban: '#7C5CFF',
}

export const ROAD_TYPE_LABEL: Record<string, string> = {
  expressway: '快速路',
  urban: '城市道路',
  roundabout: '环岛',
  bridge: '桥梁',
  overpass: '立交',
  ramp: '匝道',
  tunnel: '隧道',
}

export const STREAM_STATE_LABEL: Record<string, string> = {
  online: '在线',
  connecting: '连接中',
  reconnecting: '重连中',
  offline: '离线',
  stopped: '已停止',
  unknown: '未知',
}
export const streamTone = (state?: string): Tone =>
  state === 'online' ? 'emerald' : state === 'reconnecting' || state === 'connecting' ? 'amber' : state ? 'rose' : 'muted'

export const RISK_LEVEL_LABEL: Record<RiskLevel, string> = {
  normal: '正常',
  busy: '关注',
  risk: '风险',
  danger: '危险',
}
export const RISK_LEVEL_TONE: Record<RiskLevel, Tone> = {
  normal: 'emerald',
  busy: 'amber',
  risk: 'rose',
  danger: 'rose',
}
export const RISK_LEVEL_COLOR: Record<RiskLevel, string> = {
  normal: COLORS.emerald,
  busy: COLORS.amber,
  risk: COLORS.rose,
  danger: '#FF315F',
}

export const PHASE_LABEL: Record<string, string> = {
  NS_STRAIGHT: '南北直行',
  NS_LEFT: '南北左转',
  EW_STRAIGHT: '东西直行',
  EW_LEFT: '东西左转',
}

export const CLASS_LABEL: Record<string, string> = {
  Person: '行人',
  Car: '小汽车',
  Van: '面包车',
  Bus: '公交车',
  Truck: '货车',
  MotorBike: '摩托车',
  Bike: '自行车',
  Tricycle: '三轮车',
  TwoWheeler: '两轮车',
  // COCO (yolo11n etc.) lowercase names
  person: '行人',
  bicycle: '自行车',
  car: '小汽车',
  motorcycle: '摩托车',
  bus: '公交车',
  truck: '货车',
}

const pad = (n: number) => String(n).padStart(2, '0')

export function fmtTime(ms: number, withDate = false): string {
  const d = new Date(ms)
  const t = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`
  return withDate ? `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${t}` : t
}

export function fmtAgo(ms: number, now = Date.now()): string {
  const s = Math.max(0, Math.round((now - ms) / 1000))
  if (s < 10) return '刚刚'
  if (s < 60) return `${s} 秒前`
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`
  return fmtTime(ms, true)
}

export function fmtDuration(sec: number | null | undefined): { value: number; unit: string } {
  if (sec == null || !isFinite(sec)) return { value: 0, unit: '分钟' }
  if (sec < 3600) return { value: Math.round((sec / 60) * 10) / 10, unit: '分钟' }
  return { value: Math.round((sec / 3600) * 10) / 10, unit: '小时' }
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
