import { Bell, ClipboardList, MonitorPlay, Network } from 'lucide-react'
import { useWorkOrders, useToast } from '../../lib/workorders'
import { useLive, useNow } from '../../lib/live'

export type PageKey = 'road' | 'monitor' | 'orders'

export const PAGES: { key: PageKey; label: string; icon: typeof Network; tone?: 'amber' }[] = [
  { key: 'road', label: '路网态势', icon: Network },
  { key: 'monitor', label: '智能监控', icon: MonitorPlay },
  { key: 'orders', label: '工单中心', icon: ClipboardList, tone: 'amber' },
]

export function Background() {
  return (
    <div className="app-bg" aria-hidden>
      <video autoPlay loop muted playsInline preload="auto" src="/assets/bg/bg.mp4" />
      <div className="app-bg-overlay" />
      <div className="cockpit-atmosphere" />
    </div>
  )
}

function TitlePlate() {
  return (
    <div className="title-plate">
      <svg aria-hidden viewBox="0 0 620 58" preserveAspectRatio="none">
        <defs>
          <linearGradient id="tpStroke" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0%" stopColor="#034D7A" stopOpacity="0" />
            <stop offset="16%" stopColor="#00D4FF" stopOpacity="0.76" />
            <stop offset="50%" stopColor="#7AF7FF" stopOpacity="0.95" />
            <stop offset="84%" stopColor="#00D4FF" stopOpacity="0.76" />
            <stop offset="100%" stopColor="#034D7A" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="tpFill" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#0A2540" stopOpacity="0.68" />
            <stop offset="100%" stopColor="#020817" stopOpacity="0.08" />
          </linearGradient>
          <filter id="tpGlow" x="-20%" y="-60%" width="140%" height="220%">
            <feGaussianBlur result="blur" stdDeviation="3" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
        <path d="M48 6H572L606 29L572 52H48L14 29L48 6Z" fill="url(#tpFill)" stroke="url(#tpStroke)" strokeWidth="1.8" />
        <path d="M118 14H502M118 44H502" filter="url(#tpGlow)" stroke="url(#tpStroke)" strokeLinecap="round" strokeWidth="1.4" />
        <path d="M54 14H96M524 14H566M54 44H96M524 44H566" filter="url(#tpGlow)" stroke="#7AF7FF" strokeLinecap="round" strokeWidth="2.2" />
        <path d="M78 7L52 29L78 51M542 7L568 29L542 51" fill="none" opacity="0.55" stroke="#00D4FF" strokeWidth="1.2" />
      </svg>
      <div className="title-plate-text">智慧交通态势感知与运维平台</div>
    </div>
  )
}

function HeaderStatus({ onBell }: { onBell: () => void }) {
  const now = useNow()
  const { trafficOnline, sandboxOnline, telemetry } = useLive()
  const { stats } = useWorkOrders()
  const d = new Date(now)
  const pending = stats?.by_status.pending ?? 0
  const online = telemetry?.streams.filter((s) => s.state === 'online').length ?? 0
  const total = telemetry?.streams.length ?? 0
  return (
    <div className="header-status">
      <div className="status-cell">
        <span className="sync-radar" data-off={!trafficOnline} />
        <div>
          <div className="status-kicker">感知引擎</div>
          <div className="status-value" style={{ color: trafficOnline ? '#22D3A0' : '#FF4D8D' }}>
            {trafficOnline ? `在线 ${online}/${total}` : '离线'}
          </div>
        </div>
      </div>
      <span className="status-divider" />
      <div className="status-cell">
        <span className="sync-radar" data-off={!sandboxOnline} />
        <div>
          <div className="status-kicker">仿真沙盘</div>
          <div className="status-value" style={{ color: sandboxOnline ? '#22D3A0' : '#8DA8C5' }}>
            {sandboxOnline ? '已连接' : '未连接'}
          </div>
        </div>
      </div>
      <span className="status-divider" />
      <div className="status-cell" style={{ flexDirection: 'column', alignItems: 'flex-end', gap: 2 }}>
        <span className="status-clock">{d.toLocaleTimeString('zh-CN', { hour12: false })}</span>
        <span className="status-kicker">
          {d.toLocaleDateString('zh-CN', { month: '2-digit', day: '2-digit', weekday: 'short' })}
        </span>
      </div>
      <button className="status-icon-btn bell" title={`待处理工单 ${pending}`} onClick={onBell}>
        <Bell size={16} />
        {pending > 0 && <span className="bell-badge">{pending > 99 ? '99+' : pending}</span>}
      </button>
    </div>
  )
}

export function Header({ page, onNavigate }: { page: PageKey; onNavigate: (p: PageKey) => void }) {
  const { stats } = useWorkOrders()
  const pending = stats?.by_status.pending ?? 0
  return (
    <header className="app-header">
      <nav className="cyber-nav-shell">
        {PAGES.map(({ key, label, icon: Icon, tone }) => (
          <button key={key} className="cyber-tab" data-active={page === key} data-tone={tone} onClick={() => onNavigate(key)}>
            <Icon />
            {label}
            {key === 'orders' && pending > 0 && <span className="cyber-tab-count">{pending}</span>}
          </button>
        ))}
      </nav>
      <TitlePlate />
      <HeaderStatus onBell={() => onNavigate('orders')} />
    </header>
  )
}

export function ToastStack() {
  const { toasts } = useToast()
  return (
    <div className="toast-stack">
      {toasts.map((t) => (
        <div key={t.id} className="toast" data-tone={t.tone}>
          <div className="toast-title">{t.title}</div>
          {t.body && <div className="toast-body">{t.body}</div>}
        </div>
      ))}
    </div>
  )
}
