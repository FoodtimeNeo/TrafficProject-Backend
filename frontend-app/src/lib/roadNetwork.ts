import type { CameraFlow, CameraMeta, RoadMeta, RoadNetwork, StreamSummary } from './types'

/** yolobase ids may be "cam01" (sandbox config) or "cam-01" (synthetic). */
export const normCamId = (id: string) => id.toLowerCase().replace(/[-_\s]/g, '')

/** Godot [x, elev, z] → SVG (x, z). Blueprint y_bp = -z, so SVG y = -y_bp = z. */
export const roadPath = (r: RoadMeta) => r.points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[2].toFixed(1)}`).join(' ')

export const roadWidth = (r: RoadMeta) => (r.bidirectional ? r.lanes_per_dir * 2 : r.lanes_per_dir) * r.lane_width

export function cameraWedge(cam: CameraMeta, scale = 0.92): string {
  const [x, yBp] = cam.blueprint_xy
  const r = cam.range_m * scale
  const half = (cam.hfov_deg * Math.PI) / 360
  const yaw = (cam.yaw_bp_deg * Math.PI) / 180
  const a1 = yaw - half
  const a2 = yaw + half
  const p1 = [x + r * Math.cos(a1), -(yBp + r * Math.sin(a1))]
  const p2 = [x + r * Math.cos(a2), -(yBp + r * Math.sin(a2))]
  return `M ${x} ${-yBp} L ${p1[0]} ${p1[1]} A ${r} ${r} 0 0 0 ${p2[0]} ${p2[1]} Z`
}

/** River polygon matching road_builder.gd (_build_ground_zones_and_river). */
export function riverPath(zMin = -360, zMax = 360, segs = 72): string {
  const left: string[] = []
  const right: string[] = []
  for (let i = 0; i <= segs; i++) {
    const z = zMin + ((zMax - zMin) * i) / segs
    const yBp = -z
    const cx = 85 + 28 * Math.sin(yBp / 150) + 10 * Math.cos(yBp / 75)
    const hw = 50 + 5 * Math.sin(yBp / 90)
    left.push(`${(cx - hw).toFixed(1)} ${z.toFixed(1)}`)
    right.unshift(`${(cx + hw).toFixed(1)} ${z.toFixed(1)}`)
  }
  return `M ${left.join(' L ')} L ${right.join(' L ')} Z`
}

export type CongestionLevel = 'free' | 'slow' | 'jam' | 'unknown'

export interface CameraLive {
  cam: CameraMeta
  stream?: StreamSummary
  flow?: CameraFlow
  /** best available values: yolobase detection first, sandbox ground truth as fallback */
  speed: number | null
  flowPerMin: number | null
  vehicles: number | null
  online: boolean
}

export function buildCameraLive(
  net: RoadNetwork,
  streams: StreamSummary[] | undefined,
  flows: Record<string, CameraFlow> | undefined,
): Map<string, CameraLive> {
  const byNorm = new Map<string, StreamSummary>()
  for (const s of streams ?? []) byNorm.set(normCamId(s.stream_id), s)
  const out = new Map<string, CameraLive>()
  for (const cam of net.cameras) {
    const stream = byNorm.get(normCamId(cam.id))
    const flow = flows?.[cam.id]
    const sOnline = stream?.state === 'online'
    let speed: number | null = null
    let flowPerMin: number | null = null
    let vehicles: number | null = null
    if (sOnline) {
      speed = stream!.tracks > 0 ? stream!.avg_speed_kmh : null
      flowPerMin = stream!.flow_per_min
      vehicles = stream!.tracks
    } else if (flow) {
      speed = flow.vehicles_in_view > 0 ? flow.avg_speed_kmh : null
      flowPerMin = flow.flow_veh_per_min
      vehicles = flow.vehicles_in_view
    }
    out.set(cam.id, { cam, stream, flow, speed, flowPerMin, vehicles, online: sOnline || !!flow })
  }
  return out
}

export interface RoadLive {
  road: RoadMeta
  cams: CameraLive[]
  speed: number | null
  flowPerMin: number
  ratio: number | null
  level: CongestionLevel
}

export function congestionOf(ratio: number | null): CongestionLevel {
  if (ratio == null) return 'unknown'
  if (ratio >= 0.65) return 'free'
  if (ratio >= 0.4) return 'slow'
  return 'jam'
}

export const CONGESTION_COLOR: Record<CongestionLevel, string> = {
  free: '#22D3A0',
  slow: '#FFB800',
  jam: '#FF4D8D',
  unknown: '#3A8FFF',
}
export const CONGESTION_LABEL: Record<CongestionLevel, string> = {
  free: '畅通',
  slow: '缓行',
  jam: '拥堵',
  unknown: '无数据',
}

export function buildRoadLive(net: RoadNetwork, camLive: Map<string, CameraLive>): RoadLive[] {
  return net.roads.map((road) => {
    const cams = net.cameras.filter((c) => c.primary_road === road.id).map((c) => camLive.get(c.id)!)
    const withSpeed = cams.filter((c) => c.speed != null)
    const anyLive = cams.some((c) => c.online)
    let speed: number | null = null
    if (withSpeed.length) speed = withSpeed.reduce((a, c) => a + (c.speed ?? 0), 0) / withSpeed.length
    else if (anyLive) speed = road.speed_limit_kmh // live but empty road = free flow
    const ratio = speed != null && road.speed_limit_kmh ? speed / road.speed_limit_kmh : null
    const flowPerMin = cams.reduce((a, c) => a + (c.flowPerMin ?? 0), 0)
    return { road, cams, speed, flowPerMin, ratio, level: congestionOf(ratio) }
  })
}
