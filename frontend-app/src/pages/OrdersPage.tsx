import { useEffect, useMemo, useState } from 'react'
import {
  CheckCircle2,
  ClipboardList,
  Clock3,
  FileText,
  Hourglass,
  ListChecks,
  MessageSquarePlus,
  PieChart,
  Play,
  Plus,
  RotateCcw,
  Search,
  ServerCrash,
  UserCheck,
  Video,
  XCircle,
} from 'lucide-react'
import type { NavFn } from '../App'
import { Badge, EChart, Empty, KpiTile, Panel, SectionHead } from '../components/hud'
import { CreateOrderModal } from '../components/orders/CreateOrderModal'
import { sandbox as sandboxApi, traffic } from '../lib/api'
import { buildBarOption, buildDonutOption, C } from '../lib/chartTheme'
import {
  TIMELINE_LABEL,
  WO_LEVEL_LABEL,
  WO_LEVEL_TONE,
  WO_SOURCE_LABEL,
  WO_STATUS_LABEL,
  WO_STATUS_TONE,
  WO_TYPE_LABEL,
  fmtAgo,
  fmtDuration,
  fmtTime,
} from '../lib/format'
import { useLive, useNow } from '../lib/live'
import { normCamId } from '../lib/roadNetwork'
import { useToast, useWorkOrders } from '../lib/workorders'
import type { WOLevel, WOSource, WOStatus, WOType, WorkOrder } from '../lib/types'

type SortKey = 'created_at' | 'level' | 'status' | 'updated_at'
const LEVEL_RANK: Record<WOLevel, number> = { high: 0, medium: 1, low: 2 }
const STATUS_RANK: Record<WOStatus, number> = { pending: 0, processing: 1, resolved: 2, closed: 3 }

export function OrdersPage({ active, navigate, focusId }: { active: boolean; navigate: NavFn; focusId: string | null }) {
  const { items, stats, online, loading, freshIds } = useWorkOrders()
  const now = useNow(5000)
  const [status, setStatus] = useState<WOStatus | 'open' | ''>('open')
  const [level, setLevel] = useState<WOLevel | ''>('')
  const [type, setType] = useState<WOType | ''>('')
  const [source, setSource] = useState<WOSource | ''>('')
  const [q, setQ] = useState('')
  const [sort, setSort] = useState<{ key: SortKey; dir: 'asc' | 'desc' }>({ key: 'created_at', dir: 'desc' })
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [creating, setCreating] = useState(false)

  useEffect(() => {
    if (focusId) {
      setSelectedId(focusId)
      setStatus('')
    }
  }, [focusId])

  const filtered = useMemo(() => {
    const kw = q.trim().toLowerCase()
    const rows = items.filter((w) => {
      if (status === 'open' ? !(w.status === 'pending' || w.status === 'processing') : status && w.status !== status) return false
      if (level && w.level !== level) return false
      if (type && w.type !== type) return false
      if (source && w.source !== source) return false
      if (kw && !`${w.id} ${w.title} ${w.description} ${w.assignee} ${w.camera_id ?? ''} ${w.road_id ?? ''}`.toLowerCase().includes(kw)) return false
      return true
    })
    const dir = sort.dir === 'asc' ? 1 : -1
    rows.sort((a, b) => {
      let d = 0
      if (sort.key === 'level') d = LEVEL_RANK[a.level] - LEVEL_RANK[b.level]
      else if (sort.key === 'status') d = STATUS_RANK[a.status] - STATUS_RANK[b.status]
      else d = a[sort.key] - b[sort.key]
      return d * dir || b.created_at - a.created_at
    })
    return rows
  }, [items, status, level, type, source, q, sort])

  // keep a sensible selection
  useEffect(() => {
    if (!active) return
    if (selectedId && items.some((w) => w.id === selectedId)) return
    setSelectedId(filtered[0]?.id ?? null)
  }, [active, filtered, items, selectedId])

  const selected = items.find((w) => w.id === selectedId) ?? null
  const avg = fmtDuration(stats?.avg_resolve_s)

  const th = (key: SortKey, label: string) => (
    <th
      data-sortable="true"
      data-sorted={sort.key === key ? sort.dir : undefined}
      onClick={() => setSort((s) => ({ key, dir: s.key === key && s.dir === 'desc' ? 'asc' : 'desc' }))}
    >
      {label}
    </th>
  )

  return (
    <div className="orders-page">
      <div className="orders-kpis">
        <KpiTile icon={<Hourglass size={22} />} label="待处理" value={stats?.by_status.pending} tone="rose" sub={`高优先级 ${stats?.open_by_level.high ?? '--'} 件`} />
        <KpiTile icon={<Play size={22} />} label="处理中" value={stats?.by_status.processing} tone="amber" />
        <KpiTile icon={<CheckCircle2 size={22} />} label="今日已解决" value={stats?.resolved_today} tone="emerald" sub={`今日新建 ${stats?.created_today ?? '--'} 件`} />
        <KpiTile icon={<Clock3 size={22} />} label="平均处置时长" value={stats?.avg_resolve_s != null ? avg.value : null} decimals={1} unit={avg.unit} tone="cyan" />
        <KpiTile icon={<ListChecks size={22} />} label="工单总量" value={stats ? Object.values(stats.by_status).reduce((a, b) => a + b, 0) : null} tone="violet" />
      </div>

      <div className="orders-grid">
        <Panel
          title="工单列表"
          sub="Work Orders"
          icon={<ClipboardList size={18} />}
          corners
          right={
            <button className="btn" data-size="sm" data-variant="solid" onClick={() => setCreating(true)} disabled={!online}>
              <Plus size={13} /> 新建工单
            </button>
          }
        >
          <div className="orders-filters">
            <div className="seg">
              {(
                [
                  ['open', '未完结'],
                  ['pending', '待处理'],
                  ['processing', '处理中'],
                  ['resolved', '已解决'],
                  ['closed', '已关闭'],
                  ['', '全部'],
                ] as [WOStatus | 'open' | '', string][]
              ).map(([k, l]) => (
                <button key={k || 'all'} data-active={status === k} onClick={() => setStatus(k)}>
                  {l}
                </button>
              ))}
            </div>
            <select className="cyber-input" value={level} onChange={(e) => setLevel(e.target.value as WOLevel | '')}>
              <option value="">全部等级</option>
              {(['high', 'medium', 'low'] as WOLevel[]).map((l) => (
                <option key={l} value={l}>
                  {WO_LEVEL_LABEL[l]}优先级
                </option>
              ))}
            </select>
            <select className="cyber-input" value={type} onChange={(e) => setType(e.target.value as WOType | '')}>
              <option value="">全部类型</option>
              {(Object.keys(WO_TYPE_LABEL) as WOType[]).map((t) => (
                <option key={t} value={t}>
                  {WO_TYPE_LABEL[t]}
                </option>
              ))}
            </select>
            <select className="cyber-input" value={source} onChange={(e) => setSource(e.target.value as WOSource | '')}>
              <option value="">全部来源</option>
              {(Object.keys(WO_SOURCE_LABEL) as WOSource[]).map((s) => (
                <option key={s} value={s}>
                  {WO_SOURCE_LABEL[s]}
                </option>
              ))}
            </select>
            <div className="input-with-icon" style={{ flex: '1 1 160px' }}>
              <Search />
              <input className="cyber-input" placeholder="编号 / 标题 / 处置人 / 点位" value={q} onChange={(e) => setQ(e.target.value)} />
            </div>
            <span className="dim font-num" style={{ whiteSpace: 'nowrap' }}>
              {filtered.length} / {items.length}
            </span>
          </div>
          <div className="hud-scroll" style={{ flex: '1 1 0', minHeight: 0 }}>
            {!online && !loading ? (
              <Empty icon={<ServerCrash />}>工单服务不可用（yolobase 未启动或未启用 work_orders）</Empty>
            ) : filtered.length === 0 ? (
              <Empty icon={<ClipboardList />}>{loading ? '加载中…' : '没有符合条件的工单'}</Empty>
            ) : (
              <table className="hud-table">
                <thead>
                  <tr>
                    <th>工单编号</th>
                    {th('level', '等级')}
                    <th>类型</th>
                    <th style={{ width: '32%' }}>标题</th>
                    <th>点位</th>
                    {th('status', '状态')}
                    <th>处置人</th>
                    {th('created_at', '创建时间')}
                    {th('updated_at', '更新')}
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((w) => (
                    <tr
                      key={w.id}
                      data-selected={w.id === selectedId}
                      data-new={freshIds.has(w.id) || undefined}
                      data-urgent={w.level === 'high' && w.status === 'pending' ? 'true' : undefined}
                      onClick={() => setSelectedId(w.id)}
                    >
                      <td className="mono">{w.id}</td>
                      <td>
                        <Badge tone={WO_LEVEL_TONE[w.level]}>{WO_LEVEL_LABEL[w.level]}</Badge>
                      </td>
                      <td>{WO_TYPE_LABEL[w.type]}</td>
                      <td style={{ maxWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis' }}>{w.title}</td>
                      <td className="mono">{w.camera_id ?? '--'}</td>
                      <td>
                        <Badge tone={WO_STATUS_TONE[w.status]} dot>
                          {WO_STATUS_LABEL[w.status]}
                        </Badge>
                      </td>
                      <td>{w.assignee || <span className="dim">未分派</span>}</td>
                      <td className="mono">{fmtTime(w.created_at, true)}</td>
                      <td className="dim">{fmtAgo(w.updated_at, now)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </Panel>

        <div className="orders-side">
          <Panel title="工单分析" sub="Statistics" icon={<PieChart size={18} />} style={{ flex: '0 0 auto' }}>
            <div className="orders-charts">
              <div style={{ height: 150 }}>
                <TypeDonut byType={stats?.by_type} />
              </div>
              <div style={{ height: 150 }}>
                <HourlyBars hourly={stats?.hourly_created} start={stats?.hourly_start_ms} />
              </div>
            </div>
          </Panel>
          <Panel title="工单详情" sub="Detail" icon={<FileText size={18} />} style={{ flex: '1 1 0' }} tone={selected?.level === 'high' && selected.status === 'pending' ? 'rose' : undefined}>
            {selected ? <OrderDetail key={selected.id} wo={selected} active={active} navigate={navigate} /> : <Empty>选择一条工单查看详情</Empty>}
          </Panel>
        </div>
      </div>
      {creating && <CreateOrderModal draft={{}} onClose={() => setCreating(false)} onCreated={(id) => setSelectedId(id)} />}
    </div>
  )
}

function OrderDetail({ wo, active, navigate }: { wo: WorkOrder; active: boolean; navigate: NavFn }) {
  const { update } = useWorkOrders()
  const { push } = useToast()
  const { network, telemetry } = useLive()
  const [assignee, setAssignee] = useState(wo.assignee)
  const [note, setNote] = useState('')
  const [busy, setBusy] = useState(false)
  const [imgIdx, setImgIdx] = useState(0)

  const cam = wo.camera_id ? network?.cameras.find((c) => normCamId(c.id) === normCamId(wo.camera_id!)) : undefined
  const road = wo.road_id ? network?.roads.find((r) => r.id === wo.road_id) : undefined
  const stream = wo.camera_id ? telemetry?.streams.find((s) => normCamId(s.stream_id) === normCamId(wo.camera_id!)) : undefined
  const snapshots = useMemo(() => {
    const t = Date.now()
    const list: string[] = []
    if (stream) list.push(traffic.frameUrl(stream.stream_id, { overlay: true, style: 'corners', t }))
    if (cam) list.push(sandboxApi.snapshotUrl(cam.id, t))
    return list
  }, [stream?.stream_id, cam?.id, active]) // eslint-disable-line react-hooks/exhaustive-deps

  const act = async (patch: Parameters<typeof update>[1], okMsg: string) => {
    setBusy(true)
    try {
      await update(wo.id, patch)
      push({ title: okMsg, body: wo.id, tone: 'emerald' })
      setNote('')
    } catch (e) {
      push({ title: '操作失败', body: e instanceof Error ? e.message : String(e), tone: 'rose' })
    } finally {
      setBusy(false)
    }
  }

  const s = wo.status
  return (
    <div className="hud-scroll order-detail">
      <div className="order-detail-head">
        <div className="font-num" style={{ fontSize: 18, color: '#7AF7FF' }}>
          {wo.id}
        </div>
        <Badge tone={WO_LEVEL_TONE[wo.level]}>{WO_LEVEL_LABEL[wo.level]}优先级</Badge>
        <Badge tone={WO_STATUS_TONE[wo.status]} dot>
          {WO_STATUS_LABEL[wo.status]}
        </Badge>
      </div>
      <div className="order-title">{wo.title}</div>

      <div className="order-detail-body">
        <dl className="kv">
          <dt>类型</dt>
          <dd>{WO_TYPE_LABEL[wo.type]}</dd>
          <dt>来源</dt>
          <dd>{WO_SOURCE_LABEL[wo.source]}</dd>
          <dt>点位</dt>
          <dd>{cam ? `${cam.code} ${cam.name}` : (wo.camera_id ?? '--')}</dd>
          <dt>路段</dt>
          <dd>{road ? road.name : (wo.road_id ?? '--')}</dd>
          <dt>创建</dt>
          <dd className="font-num">{fmtTime(wo.created_at, true)}</dd>
          <dt>解决</dt>
          <dd className="font-num">{wo.resolved_at ? fmtTime(wo.resolved_at, true) : '--'}</dd>
        </dl>
        <div className="order-snap">
          {snapshots[imgIdx] ? (
            <img src={snapshots[imgIdx]} alt="" onError={() => setImgIdx((i) => i + 1)} />
          ) : (
            <div className="thumb-off">
              <Video size={18} />
              <span>无关联画面</span>
            </div>
          )}
          {wo.camera_id && (
            <button className="btn order-snap-btn" data-size="sm" onClick={() => navigate('monitor', { cam: wo.camera_id! })}>
              <Video size={12} /> 查看监控
            </button>
          )}
        </div>
      </div>
      {wo.description && <div className="order-desc">{wo.description}</div>}

      <SectionHead>处置操作</SectionHead>
      <div className="order-actions">
        <div className="input-with-icon" style={{ flex: '1 1 auto' }}>
          <UserCheck />
          <input className="cyber-input" placeholder="处置人" value={assignee} maxLength={40} onChange={(e) => setAssignee(e.target.value)} />
        </div>
        <button className="btn" data-size="sm" disabled={busy || assignee.trim() === wo.assignee || s === 'closed'} onClick={() => act({ assignee: assignee.trim() }, '已分派')}>
          分派
        </button>
      </div>
      <div className="order-actions">
        {s === 'pending' && (
          <button className="btn" data-tone="amber" disabled={busy} onClick={() => act({ status: 'processing', assignee: assignee.trim() || undefined, note }, '已开始处理')}>
            <Play size={13} /> 开始处理
          </button>
        )}
        {(s === 'pending' || s === 'processing') && (
          <button className="btn" data-tone="emerald" disabled={busy} onClick={() => act({ status: 'resolved', note }, '工单已解决')}>
            <CheckCircle2 size={13} /> 标记解决
          </button>
        )}
        {s === 'resolved' && (
          <button className="btn" data-tone="amber" disabled={busy} onClick={() => act({ status: 'processing', note }, '已重新打开')}>
            <RotateCcw size={13} /> 重新处理
          </button>
        )}
        {s !== 'closed' && (
          <button className="btn" data-tone="rose" disabled={busy} onClick={() => act({ status: 'closed', note }, '工单已关闭')}>
            <XCircle size={13} /> 关闭
          </button>
        )}
        {s === 'closed' && (
          <button className="btn" disabled={busy} onClick={() => act({ status: 'pending', note }, '工单已重开')}>
            <RotateCcw size={13} /> 重开
          </button>
        )}
      </div>
      <div className="order-actions">
        <input className="cyber-input" style={{ flex: '1 1 auto' }} placeholder="处置备注（随状态变更一起记录）" value={note} maxLength={500} onChange={(e) => setNote(e.target.value)} />
        <button className="btn" data-size="sm" disabled={busy || !note.trim()} onClick={() => act({ note: note.trim() }, '备注已添加')}>
          <MessageSquarePlus size={13} /> 备注
        </button>
      </div>

      <SectionHead>处置时间线</SectionHead>
      <ol className="timeline">
        {[...wo.timeline].reverse().map((e, i) => (
          <li key={i} data-action={e.action}>
            <span className="timeline-dot" />
            <div className="timeline-head">
              <span>{TIMELINE_LABEL[e.action] ?? e.action}</span>
              <span className="dim">{e.by}</span>
              <span className="font-num dim" style={{ marginLeft: 'auto' }}>
                {fmtTime(e.t, true)}
              </span>
            </div>
            {e.note && <div className="timeline-note">{e.note}</div>}
          </li>
        ))}
      </ol>
    </div>
  )
}

function TypeDonut({ byType }: { byType?: Partial<Record<WOType, number>> }) {
  const option = useMemo(() => {
    const data = Object.entries(byType ?? {})
      .filter(([, v]) => (v ?? 0) > 0)
      .sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0))
      .map(([k, v]) => ({ name: WO_TYPE_LABEL[k as WOType] ?? k, value: v ?? 0 }))
    const total = data.reduce((a, d) => a + d.value, 0)
    return buildDonutOption(data.length ? data : [{ name: '暂无', value: 0, color: 'rgba(90,117,149,0.4)' }], { value: String(total), label: '累计工单' })
  }, [byType])
  return <EChart option={option} />
}

function HourlyBars({ hourly, start }: { hourly?: number[]; start?: number }) {
  const option = useMemo(() => {
    const h = hourly ?? Array(24).fill(0)
    const labels = h.map((_, i) => String(new Date((start ?? Date.now() - 864e5) + i * 36e5 + 36e5).getHours()).padStart(2, '0'))
    return buildBarOption(labels, [{ name: '新建工单', data: h, color: C.cyan }])
  }, [hourly, start])
  return <EChart option={option} />
}
