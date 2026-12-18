import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Locate, Minus, Plus } from 'lucide-react'
import type { RoadNetwork, SandboxEvent, SignalLive, VehicleDot } from '../../lib/types'
import {
  CONGESTION_COLOR,
  cameraWedge,
  riverPath,
  roadPath,
  roadWidth,
  type CameraLive,
  type RoadLive,
} from '../../lib/roadNetwork'
import { EVENT_LABEL, STREAM_STATE_LABEL, ZONE_COLOR, clamp } from '../../lib/format'
import { useHoverTip } from '../hud'

const BASE = { x: -480, y: -350, w: 960, h: 700 }

interface View {
  cx: number
  cy: number
  zoom: number
}

export interface MapLayers {
  fov: boolean
  vehicles: boolean
  congestion: boolean
  buildings: boolean
}

interface Props {
  network: RoadNetwork
  roads: RoadLive[]
  cams: Map<string, CameraLive>
  vehicles: VehicleDot[]
  events: SandboxEvent[]
  signals?: Record<string, SignalLive>
  layers: MapLayers
  selectedCam: string | null
  focus: { x: number; y: number; key: number } | null
  onSelectCam: (id: string | null) => void
  overlay?: ReactNode
}

/** Static base layer (environment + road casings), memoized separately from live layers. */
const BaseLayer = memo(function BaseLayer({ network, buildings }: { network: RoadNetwork; buildings: boolean }) {
  const env = network.environment
  const river = useMemo(() => riverPath(), [])
  const grid = []
  for (let gx = -400; gx <= 400; gx += 100) grid.push(<line key={`x${gx}`} x1={gx} y1={-350} x2={gx} y2={350} />)
  for (let gy = -300; gy <= 300; gy += 100) grid.push(<line key={`y${gy}`} x1={-480} y1={gy} x2={480} y2={gy} />)
  const m = env?.mountain
  return (
    <g>
      <g stroke="rgba(0,212,255,0.07)" strokeWidth={1}>{grid}</g>
      {env?.parks?.map(([x, y, w, h], i) => (
        <rect key={i} x={x} y={-(y + h)} width={w} height={h} fill="rgba(34,211,160,0.07)" stroke="rgba(34,211,160,0.25)" strokeDasharray="4 4" />
      ))}
      <path d={river} fill="url(#riverFill)" stroke="rgba(58,143,255,0.45)" strokeWidth={1.2} />
      {m && (
        <g>
          <ellipse cx={m.center_godot[0]} cy={m.center_godot[2]} rx={m.radius_x} ry={m.radius_z} fill="url(#mountainFill)" stroke="rgba(34,211,160,0.3)" />
          {[0.72, 0.46, 0.22].map((k) => (
            <ellipse key={k} cx={m.center_godot[0]} cy={m.center_godot[2]} rx={m.radius_x * k} ry={m.radius_z * k} fill="none" stroke="rgba(34,211,160,0.18)" strokeDasharray="3 4" />
          ))}
        </g>
      )}
      {buildings &&
        env?.building_blocks?.map((b, i) => {
          const [x, y, w, h] = b.bp_rect
          const a = clamp(0.05 + b.floors / 160, 0.06, 0.28)
          return <rect key={i} x={x + w * 0.07} y={-(y + h) + h * 0.07} width={w * 0.86} height={h * 0.86} fill={`rgba(0,212,255,${a})`} stroke="rgba(122,247,255,0.28)" strokeWidth={0.8} />
        })}
      {network.roads.map((r) => (
        <path
          key={r.id}
          d={roadPath(r)}
          fill="none"
          stroke={r.type === 'tunnel' ? 'rgba(255,184,0,0.35)' : 'rgba(4,22,40,0.95)'}
          strokeWidth={roadWidth(r) + 4}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={r.type === 'tunnel' ? '10 6' : undefined}
        />
      ))}
    </g>
  )
})

export function NetworkMap({ network, roads, cams, vehicles, events, signals, layers, selectedCam, focus, onSelectCam, overlay }: Props) {
  const wrap = useRef<HTMLDivElement>(null)
  const [view, setView] = useState<View>({ cx: 0, cy: 0, zoom: 1 })
  const drag = useRef<{ x: number; y: number; cx: number; cy: number; moved: boolean } | null>(null)
  const tip = useHoverTip()

  const vb = useMemo(() => {
    const w = BASE.w / view.zoom
    const h = BASE.h / view.zoom
    return { x: view.cx - w / 2, y: view.cy - h / 2, w, h }
  }, [view])

  const clampView = (v: View): View => {
    const zoom = clamp(v.zoom, 1, 6)
    const hw = BASE.w / zoom / 2
    const hh = BASE.h / zoom / 2
    return {
      zoom,
      cx: clamp(v.cx, BASE.x + hw, BASE.x + BASE.w - hw),
      cy: clamp(v.cy, BASE.y + hh, BASE.y + BASE.h - hh),
    }
  }

  useEffect(() => {
    if (focus) setView((v) => clampView({ cx: focus.x, cy: focus.y, zoom: Math.max(v.zoom, 2.4) }))
  }, [focus])

  // Wheel zoom around cursor (native listener so we can preventDefault)
  useEffect(() => {
    const el = wrap.current
    if (!el) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = el.getBoundingClientRect()
      setView((v) => {
        const w = BASE.w / v.zoom
        const h = BASE.h / v.zoom
        // preserveAspectRatio meet: compute scale and offsets
        const s = Math.min(rect.width / w, rect.height / h)
        const ox = (rect.width - w * s) / 2
        const oy = (rect.height - h * s) / 2
        const wx = v.cx - w / 2 + (e.clientX - rect.left - ox) / s
        const wy = v.cy - h / 2 + (e.clientY - rect.top - oy) / s
        const zoom = clamp(v.zoom * (e.deltaY < 0 ? 1.18 : 1 / 1.18), 1, 6)
        const k = v.zoom / zoom
        return clampView({ zoom, cx: wx + (v.cx - wx) * k, cy: wy + (v.cy - wy) * k })
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [])

  const onPointerDown = (e: React.PointerEvent) => {
    drag.current = { x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy, moved: false }
  }
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current
    if (!d || !wrap.current) return
    const rect = wrap.current.getBoundingClientRect()
    const s = Math.min(rect.width / vb.w, rect.height / vb.h)
    const dx = (e.clientX - d.x) / s
    const dy = (e.clientY - d.y) / s
    if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 4) {
      if (!d.moved) (e.currentTarget as Element).setPointerCapture(e.pointerId)
      d.moved = true
    }
    if (d.moved) setView((v) => clampView({ ...v, cx: d.cx - dx, cy: d.cy - dy }))
  }
  const onPointerUp = () => {
    setTimeout(() => (drag.current = null), 0)
  }
  const clickGuard = useCallback((fn: () => void) => () => {
    if (drag.current?.moved) return
    fn()
  }, [])

  const eventCams = useMemo(() => new Set(events.flatMap((e) => e.visible_cameras)), [events])
  const k = 1 / Math.sqrt(view.zoom) // keep markers readable when zoomed

  return (
    <div
      ref={wrap}
      className="netmap"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerLeave={onPointerUp}
    >
      <svg viewBox={`${vb.x} ${vb.y} ${vb.w} ${vb.h}`} preserveAspectRatio="xMidYMid meet" onClick={clickGuard(() => onSelectCam(null))}>
        <defs>
          <linearGradient id="riverFill" x1="0" x2="1">
            <stop offset="0" stopColor="#0b3a66" stopOpacity="0.55" />
            <stop offset="0.5" stopColor="#1263a8" stopOpacity="0.45" />
            <stop offset="1" stopColor="#0b3a66" stopOpacity="0.55" />
          </linearGradient>
          <radialGradient id="mountainFill">
            <stop offset="0" stopColor="#1d5a49" stopOpacity="0.5" />
            <stop offset="1" stopColor="#0b2a2a" stopOpacity="0.2" />
          </radialGradient>
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="2.2" result="b" />
            <feMerge>
              <feMergeNode in="b" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <BaseLayer network={network} buildings={layers.buildings} />

        {/* Road surfaces coloured by congestion + flowing dashes */}
        {roads.map((rl) => {
          const r = rl.road
          const d = roadPath(r)
          const w = roadWidth(r)
          const col = layers.congestion ? CONGESTION_COLOR[rl.level] : '#3A8FFF'
          return (
            <g
              key={r.id}
              {...tip.bind({
                title: r.name,
                rows: [
                  ['类型 / 车道', `${r.type} · ${r.lanes_per_dir}×${r.bidirectional ? 2 : 1}`],
                  ['限速', `${r.speed_limit_kmh} km/h`],
                  ['平均车速', rl.speed != null ? `${rl.speed.toFixed(1)} km/h` : '--'],
                  ['流量', `${rl.flowPerMin.toFixed(0)} 辆/分`],
                  ['覆盖摄像头', rl.cams.map((c) => c.cam.code).join(' ') || '无'],
                ],
              })}
            >
              <path d={d} fill="none" stroke={col} strokeOpacity={0.34} strokeWidth={w} strokeLinecap="round" strokeLinejoin="round" />
              <path
                className="road-flow"
                d={d}
                fill="none"
                stroke={col}
                strokeWidth={Math.max(1.2, w * 0.16)}
                strokeLinecap="round"
                strokeDasharray="10 14"
                filter="url(#glow)"
                style={{ animationDuration: rl.level === 'jam' ? '4.5s' : rl.level === 'slow' ? '2.6s' : '1.4s' }}
              />
              {/* wide invisible hit area */}
              <path d={d} fill="none" stroke="transparent" strokeWidth={w + 10} />
            </g>
          )
        })}

        {/* Nodes */}
        {network.nodes.map((n) => {
          const [x, , z] = n.position
          if (n.kind === 'signal') {
            const st = signals?.[n.id]
            const ns = st?.phase?.startsWith('NS')
            const col = !st ? '#5A7595' : st.sub_state === 'yellow' ? '#FFB800' : st.sub_state === 'red' ? '#FF4D8D' : '#22D3A0'
            return (
              <g key={n.id} {...tip.bind({ title: `${n.name}（${n.id}）`, rows: st ? [['相位', st.phase], ['剩余', `${st.remaining_s}s`]] : [['状态', '无实时数据']] })}>
                <rect x={x - 9 * k} y={z - 9 * k} width={18 * k} height={18 * k} fill="rgba(4,22,40,0.9)" stroke="#7AF7FF" strokeWidth={1} transform={`rotate(45 ${x} ${z})`} />
                <circle cx={x} cy={z} r={4 * k} fill={col} filter="url(#glow)" />
                {st && <line x1={x - (ns ? 0 : 7 * k)} y1={z - (ns ? 7 * k : 0)} x2={x + (ns ? 0 : 7 * k)} y2={z + (ns ? 7 * k : 0)} stroke={col} strokeWidth={1.4} />}
              </g>
            )
          }
          if (n.kind === 'portal')
            return (
              <g key={n.id} {...tip.bind({ title: n.name, rows: [['类型', '出入口'], ['编号', n.id]] })}>
                <circle cx={x} cy={z} r={6 * k} fill="rgba(255,184,0,0.2)" stroke="#FFB800" strokeWidth={1.4} />
                <text x={x} y={z - 10 * k} fontSize={10 * k} fill="#FFE3A3" textAnchor="middle" className="map-label">
                  {n.id}
                </text>
              </g>
            )
          if (n.kind === 'roundabout')
            return <circle key={n.id} cx={x} cy={z} r={5 * k} fill="none" stroke="rgba(122,247,255,0.6)" strokeDasharray="2 2" />
          return null
        })}

        {/* Camera FOV wedges */}
        {layers.fov &&
          network.cameras.map((cam) => {
            const live = cams.get(cam.id)
            const sel = cam.id === selectedCam
            const evt = eventCams.has(cam.id)
            const col = evt ? '#FF4D8D' : ZONE_COLOR[cam.zone]
            return (
              <path
                key={cam.id}
                d={cameraWedge(cam)}
                fill={col}
                fillOpacity={sel ? 0.3 : evt ? 0.24 : live?.online ? 0.1 : 0.04}
                stroke={col}
                strokeOpacity={sel ? 0.9 : 0.35}
                strokeWidth={sel ? 1.6 : 0.6}
                pointerEvents="none"
              />
            )
          })}

        {/* Vehicles */}
        {layers.vehicles &&
          vehicles.map((v) => (
            <circle key={v.id} cx={v.x} cy={-v.y_bp} r={(v.anomaly ? 4 : 2.2) * k} fill={v.anomaly ? '#FF4D8D' : v.speed_kmh < 8 ? '#FFB800' : '#E0FAFF'} opacity={0.9} pointerEvents="none" />
          ))}

        {/* Incident radar pings */}
        {events.map((ev) => {
          const [x, yBp] = ev.blueprint_xy
          return (
            <g key={ev.event_id} transform={`translate(${x} ${-yBp})`} {...tip.bind({ title: `${EVENT_LABEL[ev.type] ?? ev.type} · ${ev.event_id}`, rows: [['摄像头', ev.target_camera], ['路段', ev.segment_id ?? '--'], ['描述', ev.description]] })}>
              <circle r={22 * k} className="radar-ping" fill="rgba(255,77,141,0.25)" stroke="#FF4D8D" strokeWidth={1.4} />
              <circle r={22 * k} className="radar-ping" style={{ animationDelay: '0.9s' }} fill="none" stroke="#FF4D8D" strokeWidth={1.2} />
              <circle r={6 * k} fill="#FF4D8D" filter="url(#glow)" />
              <text y={-14 * k} fontSize={11 * k} textAnchor="middle" fill="#FFD6E5" className="map-label">
                {EVENT_LABEL[ev.type] ?? ev.type}
              </text>
            </g>
          )
        })}

        {/* Camera pins */}
        {network.cameras.map((cam) => {
          const live = cams.get(cam.id)
          const [x, yBp] = cam.blueprint_xy
          const sel = cam.id === selectedCam
          const state = live?.stream?.state
          const col = eventCams.has(cam.id)
            ? '#FF4D8D'
            : state === 'online'
              ? ZONE_COLOR[cam.zone]
              : state === 'reconnecting' || state === 'connecting'
                ? '#FFB800'
                : live?.online
                  ? ZONE_COLOR[cam.zone]
                  : '#5A7595'
          const r = (sel ? 9 : 7) * k
          return (
            <g
              key={cam.id}
              className="cam-pin"
              transform={`translate(${x} ${-yBp})`}
              onClick={(e) => {
                e.stopPropagation()
                if (!drag.current?.moved) onSelectCam(cam.id)
              }}
              {...tip.bind({
                title: `${cam.code} ${cam.name}`,
                rows: [
                  ['状态', STREAM_STATE_LABEL[state ?? ''] ?? (live?.online ? '仿真在线' : '无数据')],
                  ['车速', live?.speed != null ? `${live.speed.toFixed(1)} km/h` : '--'],
                  ['流量', live?.flowPerMin != null ? `${live.flowPerMin.toFixed(0)} 辆/分` : '--'],
                ],
              })}
            >
              {sel && <circle r={r + 6 * k} fill="none" stroke={col} strokeWidth={1.2} className="radar-ping" />}
              <circle r={r} fill={sel ? col : 'rgba(2,8,23,0.92)'} stroke={col} strokeWidth={1.6} filter="url(#glow)" />
              <text y={3.2 * k} fontSize={7.5 * k} fontWeight={700} textAnchor="middle" fill={sel ? '#02101e' : '#E8F4FF'} className="map-num">
                {cam.code.replace('C', '')}
              </text>
            </g>
          )
        })}
      </svg>

      <div className="netmap-zoom">
        <button className="status-icon-btn" onClick={() => setView((v) => clampView({ ...v, zoom: v.zoom * 1.3 }))} title="放大">
          <Plus size={14} />
        </button>
        <button className="status-icon-btn" onClick={() => setView((v) => clampView({ ...v, zoom: v.zoom / 1.3 }))} title="缩小">
          <Minus size={14} />
        </button>
        <button className="status-icon-btn" onClick={() => setView({ cx: 0, cy: 0, zoom: 1 })} title="复位">
          <Locate size={14} />
        </button>
      </div>
      <div className="netmap-scale font-num">
        <i style={{ width: `${(100 / vb.w) * 100}%` }} />
        100 m · ×{view.zoom.toFixed(1)}
      </div>
      {overlay}
      {tip.node}
    </div>
  )
}
