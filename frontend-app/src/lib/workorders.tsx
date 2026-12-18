import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { workOrders, type WOCreate, type WOPatch } from './api'
import { WO_LEVEL_LABEL, WO_TYPE_LABEL, type Tone } from './format'
import { useInterval, useLive } from './live'
import type { WorkOrder, WorkOrderStats } from './types'

// ---------------- toasts ----------------
export interface ToastItem {
  id: number
  title: string
  body?: string
  tone?: Tone
}
interface ToastCtx {
  toasts: ToastItem[]
  push: (t: Omit<ToastItem, 'id'>) => void
}
const ToastContext = createContext<ToastCtx | null>(null)

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const seq = useRef(0)
  const push = useCallback((t: Omit<ToastItem, 'id'>) => {
    const id = ++seq.current
    setToasts((prev) => [...prev.slice(-3), { ...t, id }])
    setTimeout(() => setToasts((prev) => prev.filter((x) => x.id !== id)), 4300)
  }, [])
  const value = useMemo(() => ({ toasts, push }), [toasts, push])
  return <ToastContext.Provider value={value}>{children}</ToastContext.Provider>
}
export function useToast() {
  const v = useContext(ToastContext)
  if (!v) throw new Error('useToast outside ToastProvider')
  return v
}

// ---------------- work orders ----------------
interface WOCtx {
  items: WorkOrder[]
  stats: WorkOrderStats | null
  online: boolean
  loading: boolean
  /** ids that arrived since the last refresh (for slide-in highlight) */
  freshIds: Set<string>
  refresh: () => Promise<void>
  create: (body: WOCreate) => Promise<WorkOrder>
  update: (id: string, body: WOPatch) => Promise<WorkOrder>
}
const WOContext = createContext<WOCtx | null>(null)

export function WorkOrderProvider({ children }: { children: ReactNode }) {
  const { telemetry } = useLive()
  const { push } = useToast()
  const [items, setItems] = useState<WorkOrder[]>([])
  const [stats, setStats] = useState<WorkOrderStats | null>(null)
  const [online, setOnline] = useState(false)
  const [loading, setLoading] = useState(true)
  const [freshIds, setFreshIds] = useState<Set<string>>(new Set())
  const known = useRef<Set<string> | null>(null)
  const lastRev = useRef<number | null>(null)
  const inflight = useRef<Promise<void> | null>(null)

  const refresh = useCallback(async () => {
    if (inflight.current) return inflight.current
    const p = (async () => {
      try {
        const [list, st] = await Promise.all([workOrders.list(), workOrders.stats()])
        setItems(list.items)
        setStats(st)
        setOnline(true)
        lastRev.current = list.rev
        const ids = new Set(list.items.map((w) => w.id))
        if (known.current) {
          const fresh = list.items.filter((w) => !known.current!.has(w.id))
          if (fresh.length) {
            setFreshIds(new Set(fresh.map((w) => w.id)))
            for (const w of fresh.slice(0, 3)) {
              if (w.source === 'manual') continue
              push({
                title: `新工单 · ${WO_TYPE_LABEL[w.type]}`,
                body: `${w.id}｜${WO_LEVEL_LABEL[w.level]}优先级｜${w.title}`,
                tone: w.level === 'high' ? 'rose' : w.level === 'medium' ? 'amber' : 'cyan',
              })
            }
          }
        }
        known.current = ids
      } catch {
        setOnline(false)
      } finally {
        setLoading(false)
        inflight.current = null
      }
    })()
    inflight.current = p
    return p
  }, [push])

  useEffect(() => {
    void refresh()
  }, [refresh])

  // Refresh when the telemetry stream reports a new work-order revision
  const rev = telemetry?.work_orders_rev
  useEffect(() => {
    if (rev != null && rev !== lastRev.current) void refresh()
  }, [rev, refresh])

  // Fallback polling (also keeps "x 分钟前" and stats fresh)
  useInterval(() => void refresh(), 15000)

  const create = useCallback(
    async (body: WOCreate) => {
      const w = await workOrders.create(body)
      known.current?.add(w.id)
      setFreshIds(new Set([w.id]))
      await refresh()
      return w
    },
    [refresh],
  )
  const update = useCallback(
    async (id: string, body: WOPatch) => {
      const w = await workOrders.update(id, body)
      setItems((prev) => prev.map((x) => (x.id === id ? w : x)))
      void refresh()
      return w
    },
    [refresh],
  )

  const value = useMemo(
    () => ({ items, stats, online, loading, freshIds, refresh, create, update }),
    [items, stats, online, loading, freshIds, refresh, create, update],
  )
  return <WOContext.Provider value={value}>{children}</WOContext.Provider>
}

export function useWorkOrders() {
  const v = useContext(WOContext)
  if (!v) throw new Error('useWorkOrders outside WorkOrderProvider')
  return v
}
