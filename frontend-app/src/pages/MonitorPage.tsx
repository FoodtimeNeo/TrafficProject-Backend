import { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowDownToLine,
  ArrowUpFromLine,
  Car,
  ChevronLeft,
  ChevronRight,
  ClipboardPlus,
  Cpu,
  Gauge,
  Layers,
  MemoryStick,
  MonitorPlay,
  Radar,
  Search,
  Timer,
  VideoOff,
  Zap,
} from 'lucide-react'
import type { NavFn } from '../App'
import { AnimatedNumber, Badge, EChart, Empty, HudCard, Panel, SectionHead, StatusDot } from '../components/hud'
import { CreateOrderModal, type OrderDraft } from '../components/orders/CreateOrderModal'
import { traffic } from '../lib/api'
import { buildDonutOption, buildLineOption, C } from '../lib/chartTheme'
import { CLASS_LABEL, RISK_LEVEL_LABEL, RISK_LEVEL_TONE, STREAM_STATE_LABEL, ZONE_LABEL, streamTone } from '../lib/format'
import { useInterval, useLive } from '../lib/live'
import { normCamId } from '../lib/roadNetwork'
import type { CameraMeta, StreamSummary, Zone } from '../lib/types'

type BoxStyle = '3d' | 'corners' | 'rect'
const PAGE_SIZE = 9

export function MonitorPage({ active, navigate, focusCam }: { active: boolean; navigate: NavFn; focusCam: string | null }) {
  const { telemetry, trafficOnline, network, history, boxes, risks, setSubscription } = useLive()
  const streams = telemetry?.streams ?? []
  const [selected, setSelected] = useState<string | null>(null)
  const [query, setQuery] = useState('')
  const [style, setStyle] = useState<BoxStyle>('3d')
  const [overlay, setOverlay] = useState(true)
  const [page, setPage] = useState(0)
  const [draft, setDraft] = useState<OrderDraft | null>(null)

  const camByNorm = useMemo(() => {
    const m = new Map<string, CameraMeta>()
    for (const c of network?.cameras ?? []) m.set(normCamId(c.id), c)
    return m
  }, [network])
  const camOf = (sid: string) => camByNorm.get(normCamId(sid))

  // Default / deep-link selection
  useEffect(() => {
    if (!streams.length) return
    if (focusCam) {
      const hit = streams.find((s) => normCamId(s.stream_id) === normCamId(focusCam))
      if (hit) {
        setSelected(hit.stream_id)
        setPage(Math.floor(streams.indexOf(hit) / PAGE_SIZE))
        return
      }
    }
    setSelected((cur) => (cur && streams.some((s) => s.stream_id === cur) ? cur : streams[0].stream_id))
  }, [focusCam, streams.length > 0]) // eslint-disable-line react-hooks/exhaustive-deps

  // Subscribe telemetry boxes for the focused stream
  useEffect(() => {
    if (active && selected) setSubscription([selected])
  }, [active, selected, setSubscription])

  const current = streams.find((s) => s.stream_id === selected)
  const currentCam = selected ? camOf(selected) : undefined
  const snap = selected ? boxes[selected] : undefined
  const currentRisk = selected ? risks[selected] : undefined
  const m = telemetry?.metrics

  // Prediction window polled at low rate
  const [pred, setPred] = useState<{ cumulative_vehicle_count: number; avg_speed_kmh: number } | null>(null)
  const loadPred = () => {
    if (!selected || !trafficOnline) return
    traffic
      .boxes(selected)
      .then((r) => setPred(r.prediction_window))
      .catch(() => setPred(null))
  }
  useEffect(() => {
    setPred(null)
    if (active) loadPred()
  }, [selected, active]) // eslint-disable-line react-hooks/exhaustive-deps
  useInterval(loadPred, 5000, active)

  // Grouped list
  const groups = useMemo(() => {
    const q = query.trim().toLowerCase()
    const g = new Map<string, StreamSummary[]>()
    for (const s of streams) {
      const cam = camOf(s.stream_id)
      const text = `${s.stream_id} ${s.name} ${cam?.name ?? ''} ${cam?.code ?? ''}`.toLowerCase()
      if (q && !text.includes(q)) continue
      const key = cam?.zone ?? 'other'
      if (!g.has(key)) g.set(key, [])
      g.get(key)!.push(s)
    }
    return [...g.entries()]
  }, [streams, query, camByNorm]) // eslint-disable-line react-hooks/exhaustive-deps

  const pages = Math.max(1, Math.ceil(streams.length / PAGE_SIZE))
  const wall = streams.slice(page * PAGE_SIZE, page * PAGE_SIZE + PAGE_SIZE)
  const online = streams.filter((s) => s.state === 'online').length

  return (
    <div className="monitor-page">
      <div className="sys-strip">
        <SysCell icon={<Zap size={18} />} label="总推理吞吐" value={m?.total_fps} decimals={1} unit="FPS" />
        <SysCell icon={<MonitorPlay size={18} />} label="单路帧率" value={m?.per_stream_fps} decimals={1} unit="FPS" />
        <SysCell icon={<Timer size={18} />} label="调度周期" value={m?.cycle_ms} decimals={1} unit="ms" tone={m && m.cycle_ms > 120 ? 'amber' : 'cyan'} />
        <SysCell icon={<Cpu size={18} />} label="模型前向" value={m?.forward_ms} decimals={1} unit="ms" />
        <SysCell icon={<MemoryStick size={18} />} label="GPU 显存" value={m ? m.gpu_vram_alloc_mb / 1024 : null} decimals={2} unit="GB" />
        <SysCell icon={<Radar size={18} />} label="在线视频流" value={trafficOnline ? online : null} unit={`/ ${streams.length || '--'}`} tone={online < streams.length ? 'amber' : 'emerald'} />
        <HudCard variant="kpi" className="sys-engine">
          <div className="sys-engine-body">
            <span className="dim">推理引擎</span>
            <span className="font-num" style={{ fontSize: 16 }}>
              {m ? `${m.backend.toUpperCase()} · ${m.precision.toUpperCase()}` : '--'}
            </span>
            <span className="dim" style={{ fontSize: 11 }}>
              {m ? `${m.model_name} · ${m.imgsz}px · stride ${m.detect_stride}` : '感知引擎离线'}
            </span>
          </div>
        </HudCard>
      </div>

      <div className="monitor-grid">
        <Panel title="点位列表" sub="Cameras" icon={<Layers size={18} />}>
          <div className="input-with-icon" style={{ marginBottom: 8 }}>
            <Search />
            <input className="cyber-input" placeholder="搜索编号 / 名称" value={query} onChange={(e) => setQuery(e.target.value)} />
          </div>
          <div className="hud-scroll cam-list">
            {!trafficOnline && !streams.length ? (
              <Empty icon={<VideoOff />}>感知引擎未连接</Empty>
            ) : (
              groups.map(([zone, list]) => (
                <div key={zone}>
                  <div className="cam-group">
                    {ZONE_LABEL[zone as Zone] ?? '其他'}
                    <span className="font-num dim">{list.length}</span>
                  </div>
                  {list.map((s) => {
                    const cam = camOf(s.stream_id)
                    return (
                      <button key={s.stream_id} className="cam-item" data-active={s.stream_id === selected} onClick={() => setSelected(s.stream_id)}>
                        <StatusDot tone={streamTone(s.state)} live={s.state === 'online'} size={7} />
                        <span className="font-num cam-code">{cam?.code ?? s.stream_id}</span>
                        <span className="cam-name">{cam?.name ?? s.name}</span>
                        <span className="font-num dim cam-fps">{s.infer_fps.toFixed(0)}</span>
                      </button>
                    )
                  })}
                </div>
              ))
            )}
          </div>
        </Panel>

        <div className="monitor-center">
          <Panel
            title={currentCam ? `${currentCam.code} · ${currentCam.name}` : (current?.name ?? '实时画面')}
            icon={<MonitorPlay size={18} />}
            corners
            className="main-view-panel"
            right={
              <>
                {current && <Badge tone={streamTone(current.state)} dot>{STREAM_STATE_LABEL[current.state] ?? current.state}</Badge>}
                <div className="seg">
                  <button data-active={overlay} onClick={() => setOverlay((v) => !v)}>
                    检测框
                  </button>
                </div>
                <div className="seg">
                  {(
                    [
                      ['3d', '立体'],
                      ['corners', '角标'],
                      ['rect', '矩形'],
                    ] as [BoxStyle, string][]
                  ).map(([k, l]) => (
                    <button key={k} data-active={style === k} disabled={!overlay} onClick={() => setStyle(k)}>
                      {l}
                    </button>
                  ))}
                </div>
              </>
            }
          >
            <div className="main-view">
              {active && selected && trafficOnline ? (
                <img key={`${selected}-${overlay}-${style}`} src={traffic.mjpegUrl(selected, { overlay, style, fps: 15 })} alt={selected} />
              ) : (
                <Empty icon={<VideoOff />}>{trafficOnline ? '请选择点位' : '感知引擎未连接，无法拉取视频'}</Empty>
              )}
              <div className="scanline" />
              {current && (
                <div className="main-view-hud font-num">
                  <span>{current.stream_id}</span>
                  <span>SRC {current.source_fps.toFixed(1)} FPS</span>
                  <span>INFER {current.infer_fps.toFixed(1)} FPS</span>
                  <span>RECONN {current.reconnects}</span>
                </div>
              )}
            </div>
          </Panel>

          <HudCard className="thumb-wall-card" bodyStyle={{ padding: 10 }}>
            <div className="thumb-wall-head">
              <SectionHead
                right={
                  <span className="pager">
                    <button className="status-icon-btn" disabled={page === 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
                      <ChevronLeft size={14} />
                    </button>
                    <span className="font-num">
                      {page + 1}/{pages}
                    </span>
                    <button className="status-icon-btn" disabled={page >= pages - 1} onClick={() => setPage((p) => Math.min(pages - 1, p + 1))}>
                      <ChevronRight size={14} />
                    </button>
                  </span>
                }
              >
                多路巡检
              </SectionHead>
            </div>
            <div className="thumb-wall">
              {wall.map((s) => (
                <Thumb key={s.stream_id} stream={s} cam={camOf(s.stream_id)} active={active} selected={s.stream_id === selected} onClick={() => setSelected(s.stream_id)} />
              ))}
              {!wall.length && <Empty>暂无视频流</Empty>}
            </div>
          </HudCard>
        </div>

        <div className="monitor-right">
          <Panel title="点位分析" sub="Analytics" icon={<Activity size={18} />} style={{ flex: '0 0 auto' }}
            right={
              <button
                className="btn"
                data-size="sm"
                data-tone="amber"
                disabled={!selected}
                onClick={() =>
                  setDraft({
                    type: 'manual',
                    level: 'medium',
                    camera_id: currentCam?.id ?? selected,
                    road_id: currentCam?.primary_road ?? null,
                    title: `${currentCam?.code ?? selected} 现场巡检发现异常`,
                    description: snap
                      ? `上报时刻：车辆 ${snap.vehicle_count} 辆，平均车速 ${snap.avg_speed_kmh.toFixed(1)} km/h，流量 ${snap.flow_per_min.toFixed(0)} 辆/分。`
                      : '',
                  })
                }
              >
                <ClipboardPlus size={13} /> 一键建单
              </button>
            }
          >
            <div className="stat-grid-2">
              <StatBig icon={<Car size={16} />} label="当前车辆" value={snap?.vehicle_count ?? current?.tracks} unit="辆" />
              <StatBig icon={<Gauge size={16} />} label="平均车速" value={snap?.avg_speed_kmh ?? current?.avg_speed_kmh} decimals={1} unit="km/h" tone="emerald" />
              <StatBig icon={<ArrowDownToLine size={16} />} label="驶入计数" value={snap?.entry_count} unit="辆" />
              <StatBig icon={<ArrowUpFromLine size={16} />} label="驶出计数" value={snap?.exit_count} unit="辆" />
              <StatBig icon={<Activity size={16} />} label="断面流量" value={snap?.flow_per_min ?? current?.flow_per_min} decimals={0} unit="辆/分" tone="amber" />
              <StatBig icon={<Zap size={16} />} label="最高车速" value={snap?.max_speed_kmh} decimals={1} unit="km/h" tone="rose" />
            </div>
            <div className="pred-strip">
              <span className="dim">15 分钟窗口</span>
              <span>
                累计 <b className="font-num tone-bright">{pred?.cumulative_vehicle_count ?? '--'}</b> 辆
              </span>
              <span>
                均速 <b className="font-num tone-bright">{pred ? pred.avg_speed_kmh.toFixed(1) : '--'}</b> km/h
              </span>
            </div>
            <RiskSummary risk={currentRisk} />
          </Panel>
          <Panel title="车型构成" sub="Classes" icon={<Car size={18} />} style={{ flex: '0 0 196px' }}>
            <ClassDonut counts={snap?.class_counts} />
          </Panel>
          <Panel title="运行趋势" sub="120s" icon={<Activity size={18} />} style={{ flex: '1 1 0', minHeight: 170 }}>
            <TrendChart points={selected ? history[selected] : undefined} />
          </Panel>
          <Panel title="目标列表" sub="Tracks" icon={<Radar size={18} />} style={{ flex: '1 1 0', minHeight: 160 }}>
            <div className="hud-scroll" style={{ flex: '1 1 0', minHeight: 0 }}>
              {snap?.boxes?.length ? (
                <table className="hud-table compact">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>类别</th>
                      <th>车速</th>
                      <th>置信度</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...snap.boxes]
                      .sort((a, b) => b.speed - a.speed)
                      .slice(0, 40)
                      .map((b) => (
                        <tr key={b.track_id}>
                          <td className="mono">#{b.track_id}</td>
                          <td>{CLASS_LABEL[b.class_name] ?? b.class_name}</td>
                          <td className="mono" style={{ color: b.speed > 80 ? C.rose : undefined }}>
                            {b.speed.toFixed(1)}
                          </td>
                          <td className="mono">{(b.confidence * 100).toFixed(0)}%</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              ) : (
                <Empty>{trafficOnline ? '当前画面无跟踪目标' : '无数据'}</Empty>
              )}
            </div>
          </Panel>
        </div>
      </div>
      {draft && <CreateOrderModal draft={draft} onClose={() => setDraft(null)} onCreated={(id) => navigate('orders', { id })} />}
    </div>
  )
}

function SysCell({ icon, label, value, decimals = 0, unit, tone = 'cyan' }: { icon: React.ReactNode; label: string; value: number | null | undefined; decimals?: number; unit?: string; tone?: 'cyan' | 'amber' | 'emerald' }) {
  return (
    <HudCard variant="kpi" interactive>
      <div className="sys-cell">
        <span className={`sys-icon tone-${tone}`}>{icon}</span>
        <div>
          <div>
            <AnimatedNumber className={`font-num-heavy tone-${tone === 'cyan' ? 'bright' : tone}`} style={{ fontSize: 24 }} value={value} decimals={decimals} />
            {unit && <span className="kpi-unit">{unit}</span>}
          </div>
          <div className="dim" style={{ fontSize: 12, marginTop: 2 }}>
            {label}
          </div>
        </div>
      </div>
    </HudCard>
  )
}

function StatBig({ icon, label, value, decimals = 0, unit, tone = 'cyan' }: { icon: React.ReactNode; label: string; value: number | null | undefined; decimals?: number; unit: string; tone?: 'cyan' | 'amber' | 'emerald' | 'rose' }) {
  return (
    <div className="stat-cell">
      <div className="l" style={{ display: 'flex', alignItems: 'center', gap: 5, marginTop: 0, marginBottom: 2 }}>
        <span className={`tone-${tone}`} style={{ display: 'inline-flex' }}>
          {icon}
        </span>
        {label}
      </div>
      <div>
        <AnimatedNumber className="v" value={value} decimals={decimals} />
        <span className="u">{unit}</span>
      </div>
    </div>
  )
}

function RiskSummary({ risk }: { risk?: import('../lib/types').StreamRisk }) {
  const tone = risk ? RISK_LEVEL_TONE[risk.risk_level] : 'muted'
  const label = risk ? RISK_LEVEL_LABEL[risk.risk_level] : '暂无数据'
  const score = risk ? `${(risk.risk_score * 100).toFixed(1)}%` : '--'
  return (
    <div className="risk-strip" data-tone={tone} data-stale={risk?.stale || undefined}>
      <div className="risk-strip-head">
        <span className={`tone-${tone}`} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <AlertTriangle size={14} />
          实时冲突风险
        </span>
        <Badge tone={tone} dot>{label}</Badge>
      </div>
      <div className="risk-strip-values">
        <strong className={`font-num tone-${tone}`}>{score}</strong>
        <span>窗口冲突 {risk?.conflict_count ?? '--'} 起</span>
        <span>活动 {risk?.active_conflict_count ?? '--'} 起</span>
        <span>最小 TTC {risk?.min_ttc_s != null ? `${risk.min_ttc_s.toFixed(2)}s` : '--'}</span>
      </div>
      {risk?.stale && <span className="dim risk-strip-stale">风险快照已过期</span>}
    </div>
  )
}

function Thumb({ stream, cam, active, selected, onClick }: { stream: StreamSummary; cam?: CameraMeta; active: boolean; selected: boolean; onClick: () => void }) {
  const [t, setT] = useState(() => Date.now())
  const [err, setErr] = useState(false)
  useInterval(() => setT(Date.now()), 1200, active)
  const ok = stream.state === 'online'
  return (
    <button className="thumb" data-selected={selected} onClick={onClick}>
      {active && ok && !err ? (
        <img src={traffic.frameUrl(stream.stream_id, { overlay: false, t })} alt="" onError={() => setErr(true)} onLoad={() => setErr(false)} />
      ) : (
        <div className="thumb-off">
          <VideoOff size={18} />
          <span>{STREAM_STATE_LABEL[stream.state] ?? stream.state}</span>
        </div>
      )}
      <div className="thumb-label">
        <StatusDot tone={streamTone(stream.state)} live={ok} size={6} />
        <span className="font-num">{cam?.code ?? stream.stream_id}</span>
        <span className="thumb-name">{cam?.name ?? stream.name}</span>
        <span className="font-num" style={{ marginLeft: 'auto' }}>
          {stream.tracks}
          <small className="dim">辆</small>
        </span>
      </div>
    </button>
  )
}

function ClassDonut({ counts }: { counts?: Record<string, number> }) {
  const option = useMemo(() => {
    const data = Object.entries(counts ?? {})
      .filter(([, v]) => v > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => ({ name: CLASS_LABEL[k] ?? k, value: v }))
    const total = data.reduce((a, d) => a + d.value, 0)
    return buildDonutOption(data.length ? data : [{ name: '无目标', value: 0, color: 'rgba(90,117,149,0.4)' }], { value: String(total), label: '目标总数' })
  }, [counts])
  return <EChart option={option} />
}

function TrendChart({ points }: { points?: { t: number; speed: number; flow: number }[] }) {
  const option = useMemo(() => {
    const p = points ?? []
    const labels = p.map((x) => {
      const d = new Date(x.t)
      return `${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`
    })
    return buildLineOption(
      labels,
      [
        { name: '车速 km/h', data: p.map((x) => Math.round(x.speed * 10) / 10), color: C.cyan },
        { name: '流量 辆/分', data: p.map((x) => Math.round(x.flow)), color: C.amber, yAxisIndex: 1, area: false },
      ],
      { dualAxis: true },
    )
  }, [points])
  if (!points || points.length < 2) return <Empty>采集中…</Empty>
  return <EChart option={option} />
}
