import { useMemo, useState } from 'react'
import { Activity, Camera, Gauge, Layers, Route, Siren, TrafficCone, Video, X } from 'lucide-react'
import type { NavFn } from '../App'
import { Badge, Bar, EChart, Empty, KpiTile, Panel, StatusDot } from '../components/hud'
import { NetworkMap, type MapLayers } from '../components/map/NetworkMap'
import { buildBarOption, buildDonutOption, C } from '../lib/chartTheme'
import {
  EVENT_LABEL,
  EVENT_TONE,
  PHASE_LABEL,
  RISK_LEVEL_LABEL,
  RISK_LEVEL_TONE,
  ROAD_TYPE_LABEL,
  STREAM_STATE_LABEL,
  ZONE_COLOR,
  ZONE_LABEL,
  streamTone,
} from '../lib/format'
import { useInterval, useLive } from '../lib/live'
import { CONGESTION_COLOR, CONGESTION_LABEL, buildCameraLive, buildRoadLive, normCamId, type CameraLive } from '../lib/roadNetwork'
import { sandbox as sandboxApi, traffic } from '../lib/api'
import { useWorkOrders } from '../lib/workorders'
import type { RoadNetwork, Zone } from '../lib/types'

const ZONES: Zone[] = ['north', 'tunnel', 'south', 'urban']

export function RoadPage({ active, navigate }: { active: boolean; navigate: NavFn }) {
  const { network, telemetry, sandbox, sandboxOnline, trafficOnline, risks } = useLive()
  const { stats } = useWorkOrders()
  const [selectedCam, setSelectedCam] = useState<string | null>(null)
  const [focus, setFocus] = useState<{ x: number; y: number; key: number } | null>(null)
  const [layers, setLayers] = useState<MapLayers>({ fov: true, vehicles: true, congestion: true, buildings: true })

  const traffic_ = sandbox?.telemetry.traffic
  const events = sandbox?.telemetry.active_events ?? []
  const camLive = useMemo(
    () => (network ? buildCameraLive(network, telemetry?.streams, traffic_?.camera_flows) : new Map<string, CameraLive>()),
    [network, telemetry?.streams, traffic_?.camera_flows],
  )
  const roadLive = useMemo(() => (network ? buildRoadLive(network, camLive) : []), [network, camLive])

  // ---- KPIs ----
  const camList = [...camLive.values()]
  const onlineCams = camList.filter((c) => (telemetry ? c.stream?.state === 'online' : c.online)).length
  const withSpeed = camList.filter((c) => c.speed != null)
  const avgSpeed = withSpeed.length
    ? withSpeed.reduce((a, c) => a + (c.speed ?? 0), 0) / withSpeed.length
    : (traffic_?.avg_network_speed_kmh ?? null)
  const totalFlow = camList.reduce((a, c) => a + (c.flowPerMin ?? 0), 0)
  const hasLive = trafficOnline || sandboxOnline
  const jamRoads = roadLive.filter((r) => r.level === 'jam').length
  const activeRisks = Object.values(risks).filter((r) => !r.stale && (r.risk_level === 'risk' || r.risk_level === 'danger'))
  const riskForCam = (id: string) => Object.entries(risks).find(([streamId]) => normCamId(streamId) === normCamId(id))?.[1]

  const selectCam = (id: string | null) => {
    setSelectedCam(id)
    const cam = id && network?.cameras.find((c) => c.id === id)
    if (cam) setFocus({ x: cam.blueprint_xy[0], y: -cam.blueprint_xy[1], key: Date.now() })
  }

  return (
    <div className="road-page">
      <div className="road-col">
        <div className="kpi-grid-2">
          <KpiTile icon={<Camera size={22} />} label="在线摄像头" value={hasLive ? onlineCams : null} suffix={<span className="kpi-unit">/{network?.cameras.length ?? 30}</span>} tone="cyan" />
          <KpiTile icon={<Gauge size={22} />} label="路网平均车速" value={hasLive ? avgSpeed : null} decimals={1} unit="km/h" tone="emerald" />
          <KpiTile icon={<Activity size={22} />} label="断面总流量" value={hasLive ? totalFlow : null} unit="辆/分" tone="amber" />
          <KpiTile
            icon={<Siren size={22} />}
            label="活动事件"
            value={sandboxOnline ? events.length : null}
            tone={events.length || activeRisks.length ? 'rose' : 'emerald'}
            sub={`风险点位 ${activeRisks.length} · 待处理工单 ${stats?.by_status.pending ?? '--'}`}
          />
        </div>
        <Panel title="路网构成" sub="Composition" icon={<Route size={18} />} style={{ flex: '0 0 228px' }}>
          {network ? <CompositionChart network={network} /> : <Empty>路网加载中…</Empty>}
        </Panel>
        <Panel title="分区运行对比" sub="Zones" icon={<Layers size={18} />} style={{ flex: '1 1 0' }}>
          {hasLive ? <ZoneChart cams={camList} /> : <Empty>感知引擎与仿真沙盘均未连接</Empty>}
        </Panel>
      </div>

      <Panel
        title="实时路网态势"
        sub={network ? `${network.dimensions_m[0]}m × ${network.dimensions_m[1]}m` : ''}
        icon={<TrafficCone size={18} />}
        corners
        className="road-map-panel"
        right={
          <div className="seg">
            {(
              [
                ['congestion', '拥堵'],
                ['fov', '视域'],
                ['vehicles', '车辆'],
                ['buildings', '建筑'],
              ] as [keyof MapLayers, string][]
            ).map(([k, l]) => (
              <button key={k} data-active={layers[k]} onClick={() => setLayers((v) => ({ ...v, [k]: !v[k] }))}>
                {l}
              </button>
            ))}
          </div>
        }
      >
        {network ? (
          <NetworkMap
            network={network}
            roads={roadLive}
            cams={camLive}
            vehicles={traffic_?.vehicles ?? []}
            events={events}
            signals={traffic_?.signals}
            layers={layers}
            selectedCam={selectedCam}
            focus={focus}
            onSelectCam={selectCam}
            overlay={
              <>
                <div className="map-legend">
                  {(['free', 'slow', 'jam', 'unknown'] as const).map((l) => (
                    <span key={l}>
                      <i style={{ background: CONGESTION_COLOR[l] }} />
                      {CONGESTION_LABEL[l]}
                    </span>
                  ))}
                  <span className="sep" />
                  {ZONES.map((z) => (
                    <span key={z}>
                      <i style={{ background: ZONE_COLOR[z], borderRadius: 99 }} />
                      {ZONE_LABEL[z]}
                    </span>
                  ))}
                </div>
                <div className="map-hud-stats">
                  <div>
                    <b className="font-num">{traffic_?.active_vehicles ?? '--'}</b>在途车辆
                  </div>
                  <div>
                    <b className="font-num tone-rose">{jamRoads}</b>拥堵路段
                  </div>
                  <div>
                    <b className="font-num tone-amber">{activeRisks.length}</b>风险点位
                  </div>
                  <div>
                    <b className="font-num">{network.roads.length}</b>路段
                  </div>
                </div>
                {selectedCam && camLive.get(selectedCam) && (
                  <CameraPopup live={camLive.get(selectedCam)!} active={active} onClose={() => setSelectedCam(null)} onOpen={() => navigate('monitor', { cam: selectedCam })} />
                )}
              </>
            }
          />
        ) : (
          <Empty>正在加载路网数据…</Empty>
        )}
      </Panel>

      <div className="road-col">
        <Panel title="实时事件" sub="Incidents" icon={<Siren size={18} />} style={{ flex: '1 1 0' }} tone={events.length ? 'rose' : undefined} right={<Badge tone={events.length ? 'rose' : 'emerald'}>{events.length} 起</Badge>}>
          <div className="hud-scroll event-list">
            {!sandboxOnline ? (
              <Empty>仿真沙盘未连接，暂无事件数据</Empty>
            ) : events.length === 0 ? (
              <Empty icon={<Siren />}>当前路网运行平稳，无活动事件</Empty>
            ) : (
              events.map((ev) => (
                <button
                  key={ev.event_id}
                  className="event-item"
                  data-tone={EVENT_TONE[ev.type] ?? 'cyan'}
                  onClick={() => {
                    setFocus({ x: ev.blueprint_xy[0], y: -ev.blueprint_xy[1], key: Date.now() })
                    setSelectedCam(ev.target_camera)
                  }}
                >
                  <div className="event-item-head">
                    <Badge tone={EVENT_TONE[ev.type] ?? 'cyan'}>{EVENT_LABEL[ev.type] ?? ev.type}</Badge>
                    <span className="font-num dim">{ev.event_id}</span>
                    <span className="font-num muted" style={{ marginLeft: 'auto' }}>
                      {ev.target_camera}
                    </span>
                  </div>
                  <div className="event-item-desc">{ev.description}</div>
                  <div className="event-item-foot dim">
                    路段 {ev.segment_id ?? '--'} · 可见 {ev.visible_cameras.length} 路
                  </div>
                </button>
              ))
            )}
          </div>
        </Panel>
        <Panel title="信号路口" sub="Signals" icon={<TrafficCone size={18} />} style={{ flex: '0 0 auto' }}>
          {network ? <SignalGrid network={network} live={traffic_?.signals} /> : <Empty>--</Empty>}
        </Panel>
        <Panel title="路段拥堵排行" sub="Top 8" icon={<Activity size={18} />} style={{ flex: '1 1 0' }}>
          <div className="hud-scroll rank-list">
            {roadLive.filter((r) => r.ratio != null).length === 0 ? (
              <Empty>暂无路段速度数据</Empty>
            ) : (
              roadLive
                .filter((r) => r.ratio != null)
                .sort((a, b) => (a.ratio ?? 1) - (b.ratio ?? 1))
                .slice(0, 8)
                .map((r, i) => {
                  const roadRisks = r.cams.map((c) => riskForCam(c.cam.id)).filter((risk) => risk && !risk.stale)
                  const peakRisk = roadRisks.reduce<(typeof roadRisks)[number] | undefined>(
                    (best, risk) => (!best || risk!.risk_score > best.risk_score ? risk : best),
                    undefined,
                  )
                  return (
                    <div key={r.road.id} className="rank-row">
                      <span className="rank-no font-num" data-top={i < 3}>
                        {i + 1}
                      </span>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div className="rank-name">
                          <span>{r.road.name}</span>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                            {peakRisk && <Badge tone={RISK_LEVEL_TONE[peakRisk.risk_level]}>{RISK_LEVEL_LABEL[peakRisk.risk_level]}</Badge>}
                            <span className="font-num" style={{ color: CONGESTION_COLOR[r.level] }}>
                              {r.speed?.toFixed(0)}
                              <small className="dim">/{r.road.speed_limit_kmh} km/h</small>
                            </span>
                          </span>
                        </div>
                        <Bar value={(r.ratio ?? 0) * 100} color={CONGESTION_COLOR[r.level]} />
                      </div>
                    </div>
                  )
                })
            )}
          </div>
        </Panel>
      </div>
    </div>
  )
}

function CompositionChart({ network }: { network: RoadNetwork }) {
  const option = useMemo(() => {
    const by: Record<string, number> = {}
    for (const r of network.roads) by[r.type] = (by[r.type] ?? 0) + r.length_m
    const total = Object.values(by).reduce((a, b) => a + b, 0)
    const data = Object.entries(by)
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => ({ name: ROAD_TYPE_LABEL[k] ?? k, value: Math.round(v) }))
    return buildDonutOption(data, { value: `${(total / 1000).toFixed(2)}`, label: '总里程 km' })
  }, [network])
  return <EChart option={option} />
}

function ZoneChart({ cams }: { cams: CameraLive[] }) {
  const option = useMemo(() => {
    const flow: number[] = []
    const speed: number[] = []
    for (const z of ZONES) {
      const zs = cams.filter((c) => c.cam.zone === z)
      flow.push(Math.round(zs.reduce((a, c) => a + (c.flowPerMin ?? 0), 0)))
      const sp = zs.filter((c) => c.speed != null)
      speed.push(sp.length ? Math.round((sp.reduce((a, c) => a + (c.speed ?? 0), 0) / sp.length) * 10) / 10 : 0)
    }
    return buildBarOption(
      ZONES.map((z) => ZONE_LABEL[z]),
      [
        { name: '流量(辆/分)', data: flow, color: C.cyan },
        { name: '车速(km/h)', data: speed, color: C.amber, yAxisIndex: 1 },
      ],
      { dualAxis: true },
    )
  }, [cams])
  return <EChart option={option} />
}

function SignalGrid({ network, live }: { network: RoadNetwork; live?: Record<string, import('../lib/types').SignalLive> }) {
  const nodes = network.nodes.filter((n) => n.kind === 'signal')
  return (
    <div className="signal-grid">
      {nodes.map((n) => {
        const st = live?.[n.id]
        const cfg = network.signals?.find((s) => s.node_id === n.id)
        const col = !st ? '#5A7595' : st.sub_state === 'yellow' ? '#FFB800' : st.sub_state === 'red' ? '#FF4D8D' : '#22D3A0'
        const q = st?.queues
        const queue = q ? q.ns_straight + q.ns_left + q.ew_straight + q.ew_left : null
        return (
          <div key={n.id} className="signal-card stat-cell">
            <div className="signal-head">
              <span className="signal-lamp" style={{ color: col }} />
              <span className="font-num" style={{ fontSize: 15 }}>
                {n.id}
              </span>
              <span className="dim signal-name">{n.name}</span>
            </div>
            <div className="signal-body">
              <span>{st ? (PHASE_LABEL[st.phase] ?? st.phase) : (cfg?.mode ?? '--')}</span>
              <span className="font-num-heavy" style={{ color: col, fontSize: 20 }}>
                {st ? `${Math.ceil(st.remaining_s)}s` : `${cfg?.cycle_s ?? '--'}s`}
              </span>
            </div>
            <div className="dim" style={{ fontSize: 11 }}>
              {st ? `排队 ${queue ?? 0} 辆 · ${st.mode}` : '配置周期 · 无实时数据'}
            </div>
          </div>
        )
      })}
    </div>
  )
}

function CameraPopup({ live, active, onClose, onOpen }: { live: CameraLive; active: boolean; onClose: () => void; onOpen: () => void }) {
  const [tick, setTick] = useState(() => Date.now())
  const [srcIdx, setSrcIdx] = useState(0)
  useInterval(() => setTick(Date.now()), 1500, active)
  const cam = live.cam
  const streamId = live.stream?.stream_id
  // Prefer yolobase (with overlay), fall back to sandbox raw snapshot
  const sources = [streamId ? traffic.frameUrl(streamId, { overlay: true, style: 'corners', t: tick }) : null, sandboxApi.snapshotUrl(cam.id, tick)].filter(Boolean) as string[]
  const src = sources[Math.min(srcIdx, sources.length - 1)]
  const state = live.stream?.state
  return (
    <div className="cam-popup glass-panel" onPointerDown={(e) => e.stopPropagation()}>
      <div className="cam-popup-head">
        <StatusDot tone={streamTone(state ?? (live.online ? 'online' : undefined))} />
        <span className="font-cn">
          {cam.code} · {cam.name}
        </span>
        <button className="status-icon-btn" style={{ marginLeft: 'auto', width: 24, height: 24 }} onClick={onClose}>
          <X size={13} />
        </button>
      </div>
      <div className="cam-popup-frame">
        {src ? <img src={src} alt={cam.name} onError={() => setSrcIdx((i) => i + 1)} /> : null}
        <span className="cam-popup-tag font-num">{STREAM_STATE_LABEL[state ?? ''] ?? '仿真'}</span>
      </div>
      <div className="cam-popup-stats">
        <div className="stat-cell">
          <div className="v">{live.speed?.toFixed(1) ?? '--'}<span className="u">km/h</span></div>
          <div className="l">平均车速</div>
        </div>
        <div className="stat-cell">
          <div className="v">{live.flowPerMin?.toFixed(0) ?? '--'}<span className="u">辆/分</span></div>
          <div className="l">流量</div>
        </div>
        <div className="stat-cell">
          <div className="v">{live.vehicles ?? '--'}</div>
          <div className="l">视野车辆</div>
        </div>
      </div>
      <div className="dim" style={{ fontSize: 12, margin: '6px 0 8px' }}>
        {ZONE_LABEL[cam.zone]} · {cam.primary_road} · 视角 {cam.hfov_deg}° / {cam.range_m}m
      </div>
      <button className="btn" data-variant="solid" style={{ width: '100%' }} onClick={onOpen}>
        <Video size={14} /> 进入监控画面
      </button>
    </div>
  )
}
