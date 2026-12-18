import NumberFlow from '@number-flow/react'
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { CircleSlash } from 'lucide-react'
import { echarts, type Option } from '../../lib/chartTheme'
import { toneColor, type Tone } from '../../lib/format'

// ---------------- HudCard (ref BevelCard) ----------------
export function HudCard({
  children,
  className = '',
  style,
  corners = false,
  variant,
  tone,
  interactive,
  bodyClassName = '',
  bodyStyle,
  onClick,
}: {
  children: ReactNode
  className?: string
  style?: CSSProperties
  corners?: boolean
  variant?: 'kpi'
  tone?: 'rose' | 'amber'
  interactive?: boolean
  bodyClassName?: string
  bodyStyle?: CSSProperties
  onClick?: () => void
}) {
  return (
    <div
      className={`hud-card ${className}`}
      data-variant={variant}
      data-tone={tone}
      data-interactive={interactive ? 'true' : undefined}
      style={style}
      onClick={onClick}
    >
      {corners && (['tl', 'tr', 'bl', 'br'] as const).map((p) => <span key={p} className="hud-corner" data-pos={p} />)}
      <div className={`hud-card-body ${bodyClassName}`} style={bodyStyle}>
        {children}
      </div>
    </div>
  )
}

/** Card with the trapezoid title bar (ref HudPanel/PanelHeader). */
export function Panel({
  title,
  sub,
  icon,
  right,
  children,
  className = '',
  style,
  bodyClassName = '',
  corners,
  tone,
}: {
  title: string
  sub?: string
  icon?: ReactNode
  right?: ReactNode
  children: ReactNode
  className?: string
  style?: CSSProperties
  bodyClassName?: string
  corners?: boolean
  tone?: 'rose' | 'amber'
}) {
  return (
    <HudCard className={className} style={style} corners={corners} tone={tone} bodyStyle={{ padding: '8px 12px 12px' }}>
      <div className="panel-title">
        <div className="panel-title-inner">
          <span className="title-mark" />
          {icon && <span className="title-glyph">{icon}</span>}
          <h2>{title}</h2>
          {sub && <span className="sub">{sub}</span>}
          <div className="panel-title-right">
            {right}
            <span className="title-ticks">
              <i />
              <i />
              <i />
            </span>
          </div>
        </div>
      </div>
      <div className={`panel-body ${bodyClassName}`} style={{ flex: '1 1 auto', minHeight: 0, display: 'flex', flexDirection: 'column' }}>
        {children}
      </div>
    </HudCard>
  )
}

export function SectionHead({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="section-head">
      <span>{children}</span>
      <span className="rail" />
      {right}
    </div>
  )
}

// ---------------- AnimatedNumber (ref AnimatedNumber, NumberFlow + flash + delta pop) ----------------
export function AnimatedNumber({
  value,
  decimals = 0,
  className = '',
  style,
  showDelta = false,
}: {
  value: number | null | undefined
  decimals?: number
  className?: string
  style?: CSSProperties
  showDelta?: boolean
}) {
  const prev = useRef<number | null>(null)
  const [flash, setFlash] = useState<{ dir: 'up' | 'down'; delta: number; key: number } | null>(null)
  const v = value == null || !isFinite(value) ? null : value

  useEffect(() => {
    if (v == null) return
    const p = prev.current
    prev.current = v
    if (p == null) return
    const delta = v - p
    if (Math.abs(delta) < Math.pow(10, -decimals) / 2) return
    setFlash({ dir: delta > 0 ? 'up' : 'down', delta, key: Date.now() })
    const t = setTimeout(() => setFlash(null), 1000)
    return () => clearTimeout(t)
  }, [v, decimals])

  if (v == null)
    return (
      <span className={`live-number ${className}`} style={style}>
        --
      </span>
    )
  return (
    <span className={`live-number ${className}`} style={style} data-flash={flash?.dir}>
      <NumberFlow
        value={v}
        format={{ minimumFractionDigits: decimals, maximumFractionDigits: decimals, useGrouping: false }}
        willChange
      />
      {showDelta && flash && (
        <span key={flash.key} className="live-number-delta" data-tone={flash.dir}>
          {flash.dir === 'up' ? '↑+' : '↓'}
          {Math.abs(flash.delta).toFixed(decimals)}
        </span>
      )}
    </span>
  )
}

// ---------------- KPI tile ----------------
export function KpiTile({
  icon,
  label,
  value,
  unit,
  decimals = 0,
  tone = 'cyan',
  sub,
  suffix,
}: {
  icon: ReactNode
  label: string
  value: number | null | undefined
  unit?: string
  decimals?: number
  tone?: Tone
  sub?: ReactNode
  suffix?: ReactNode
}) {
  const color = toneColor(tone)
  return (
    <HudCard variant="kpi" interactive>
      <div className="kpi">
        <div
          className="kpi-icon"
          style={{ color, background: `radial-gradient(circle, ${color}66 0%, rgba(0,0,0,0) 62%)`, boxShadow: `0 0 22px ${color}40` }}
        >
          {icon}
        </div>
        <div style={{ minWidth: 0 }}>
          <div>
            <AnimatedNumber className="kpi-value" value={value} decimals={decimals} style={{ color }} showDelta />
            {suffix}
            {unit && <span className="kpi-unit">{unit}</span>}
          </div>
          <div className="kpi-label">{label}</div>
          {sub && <div className="kpi-sub">{sub}</div>}
        </div>
      </div>
    </HudCard>
  )
}

export function Badge({ tone = 'cyan', children, dot }: { tone?: Tone; children: ReactNode; dot?: boolean }) {
  return (
    <span className="badge" data-tone={tone}>
      {dot && <span className="dot" style={{ width: 6, height: 6, color: toneColor(tone) }} />}
      {children}
    </span>
  )
}

export function StatusDot({ tone, live = true, size = 8 }: { tone: Tone; live?: boolean; size?: number }) {
  return <span className="dot" data-live={live} style={{ color: toneColor(tone), width: size, height: size }} />
}

export function Bar({ value, max = 100, color = '#00D4FF' }: { value: number; max?: number; color?: string }) {
  const pct = Math.max(0, Math.min(100, max ? (value / max) * 100 : 0))
  return (
    <div className="bar">
      <i style={{ width: `${pct}%`, color }} />
    </div>
  )
}

export function Empty({ children, icon }: { children: ReactNode; icon?: ReactNode }) {
  return (
    <div className="empty">
      {icon ?? <CircleSlash />}
      <div>{children}</div>
    </div>
  )
}

// ---------------- Tooltip ----------------
export interface TipData {
  title: string
  rows?: [string, ReactNode][]
}

export function useHoverTip() {
  const [tip, setTip] = useState<{ x: number; y: number; data: TipData } | null>(null)
  const bind = (data: TipData) => ({
    onMouseEnter: (e: React.MouseEvent) => setTip({ x: e.clientX, y: e.clientY, data }),
    onMouseMove: (e: React.MouseEvent) => setTip({ x: e.clientX, y: e.clientY, data }),
    onMouseLeave: () => setTip(null),
  })
  const node = tip ? <HoverTip x={tip.x} y={tip.y} data={tip.data} /> : null
  return { bind, node, hide: () => setTip(null) }
}

function HoverTip({ x, y, data }: { x: number; y: number; data: TipData }) {
  const ref = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState({ left: x + 14, top: y + 14 })
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const w = el.offsetWidth
    const h = el.offsetHeight
    setPos({
      left: x + 14 + w > innerWidth - 8 ? x - w - 14 : x + 14,
      top: y + 14 + h > innerHeight - 8 ? y - h - 14 : y + 14,
    })
  }, [x, y])
  return createPortal(
    <div ref={ref} className="hud-tooltip" style={pos}>
      <div className="hud-tooltip-title">{data.title}</div>
      {data.rows?.map(([k, v]) => (
        <div className="hud-tooltip-row" key={k}>
          <span>{k}</span>
          <span>{v}</span>
        </div>
      ))}
    </div>,
    document.body,
  )
}

// ---------------- ECharts wrapper ----------------
export function EChart({ option, style, className }: { option: Option; style?: CSSProperties; className?: string }) {
  const el = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)

  useEffect(() => {
    if (!el.current) return
    const c = echarts.init(el.current, undefined, { renderer: 'canvas' })
    chart.current = c
    const ro = new ResizeObserver(() => {
      if (el.current && el.current.clientWidth > 0) c.resize()
    })
    ro.observe(el.current)
    return () => {
      ro.disconnect()
      c.dispose()
      chart.current = null
    }
  }, [])

  useEffect(() => {
    chart.current?.setOption(option, { notMerge: false, lazyUpdate: true })
  }, [option])

  return <div ref={el} className={className} style={{ width: '100%', height: '100%', minHeight: 0, ...style }} />
}

// ---------------- Modal ----------------
export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [onClose])
  return createPortal(
    <div className="modal-mask" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal">
        <Panel title={title} corners>
          {children}
        </Panel>
      </div>
    </div>,
    document.body,
  )
}
