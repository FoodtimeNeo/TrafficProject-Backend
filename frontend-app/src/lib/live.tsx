import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { SANDBOX_WS, TELEMETRY_WS, loadRoadNetwork } from './api'
import type { RoadNetwork, SandboxState, StreamRisk, StreamSnapshot, TelemetryMessage } from './types'

/** One sample per second per stream, kept for HISTORY_S seconds (client-side sliding history). */
export const HISTORY_S = 120
export interface HistPoint {
  t: number
  speed: number
  flow: number
  tracks: number
}

interface LiveCtx {
  telemetry: TelemetryMessage | null
  trafficOnline: boolean
  sandbox: SandboxState | null
  sandboxOnline: boolean
  network: RoadNetwork | null
  history: Record<string, HistPoint[]>
  networkHistory: { t: number; speed: number; flow: number; fps: number }[]
  boxes: Record<string, StreamSnapshot>
  risks: Record<string, StreamRisk>
  setSubscription: (ids: string[]) => void
}

const Ctx = createContext<LiveCtx | null>(null)

/** Reconnecting WebSocket helper. */
function useSocket(
  url: () => string,
  onMessage: (data: unknown) => void,
  onOpen?: (ws: WebSocket) => void,
): { online: boolean; wsRef: React.MutableRefObject<WebSocket | null> } {
  const [online, setOnline] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const handlers = useRef({ onMessage, onOpen })
  handlers.current = { onMessage, onOpen }

  useEffect(() => {
    let closed = false
    let retry = 1000
    let timer: ReturnType<typeof setTimeout> | undefined
    let staleTimer: ReturnType<typeof setInterval> | undefined
    let lastMsg = 0

    const connect = () => {
      if (closed) return
      let ws: WebSocket
      try {
        ws = new WebSocket(url())
      } catch {
        timer = setTimeout(connect, retry)
        return
      }
      wsRef.current = ws
      ws.onopen = () => {
        retry = 1000
        handlers.current.onOpen?.(ws)
      }
      ws.onmessage = (ev) => {
        lastMsg = Date.now()
        setOnline(true)
        try {
          handlers.current.onMessage(JSON.parse(ev.data))
        } catch {
          /* ignore malformed */
        }
      }
      ws.onclose = () => {
        wsRef.current = null
        setOnline(false)
        if (!closed) {
          timer = setTimeout(connect, retry)
          retry = Math.min(retry * 2, 10000)
        }
      }
      ws.onerror = () => ws.close()
    }
    connect()
    // Mark offline if the stream goes silent
    staleTimer = setInterval(() => {
      if (lastMsg && Date.now() - lastMsg > 5000) setOnline(false)
    }, 2000)
    return () => {
      closed = true
      clearTimeout(timer)
      clearInterval(staleTimer)
      wsRef.current?.close()
    }
  }, [url])

  return { online, wsRef }
}

export function LiveDataProvider({ children }: { children: ReactNode }) {
  const [telemetry, setTelemetry] = useState<TelemetryMessage | null>(null)
  const [sandbox, setSandbox] = useState<SandboxState | null>(null)
  const [network, setNetwork] = useState<RoadNetwork | null>(null)
  const [history, setHistory] = useState<Record<string, HistPoint[]>>({})
  const [networkHistory, setNetworkHistory] = useState<LiveCtx['networkHistory']>([])
  const [boxes, setBoxes] = useState<Record<string, StreamSnapshot>>({})
  const [risks, setRisks] = useState<Record<string, StreamRisk>>({})

  const latest = useRef<TelemetryMessage | null>(null)
  const lastRender = useRef(0)
  const subscription = useRef<string[]>([])

  const sendSub = (ws: WebSocket | null) => {
    if (ws && ws.readyState === WebSocket.OPEN && subscription.current.length)
      ws.send(JSON.stringify({ subscribe: subscription.current }))
  }

  const tel = useSocket(
    TELEMETRY_WS,
    (data) => {
      const msg = data as TelemetryMessage
      if (!msg || !Array.isArray(msg.streams)) return
      latest.current = msg
      // Throttle React updates to 1 Hz (lets NumberFlow/ECharts transitions settle); telemetry arrives at 10 Hz
      const now = Date.now()
      if (now - lastRender.current >= 1000) {
        lastRender.current = now
        setTelemetry(msg)
        setBoxes(msg.boxes ?? {})
        setRisks(msg.risks ?? {})
      }
    },
    (ws) => sendSub(ws),
  )

  const sb = useSocket(SANDBOX_WS, (data) => {
    const msg = data as SandboxState & { kind?: string }
    if (msg?.kind === 'state' && msg.telemetry) setSandbox(msg)
  })

  // 1 Hz history sampler
  useEffect(() => {
    const id = setInterval(() => {
      const m = latest.current
      if (!m) return
      const t = Date.now()
      const cutoff = t - HISTORY_S * 1000
      setHistory((prev) => {
        const next: Record<string, HistPoint[]> = {}
        for (const s of m.streams) {
          const arr = (prev[s.stream_id] ?? []).filter((p) => p.t >= cutoff)
          arr.push({ t, speed: s.avg_speed_kmh, flow: s.flow_per_min, tracks: s.tracks })
          next[s.stream_id] = arr
        }
        return next
      })
      const online = m.streams.filter((s) => s.state === 'online')
      const speed = online.length ? online.reduce((a, s) => a + s.avg_speed_kmh, 0) / online.length : 0
      const flow = m.streams.reduce((a, s) => a + s.flow_per_min, 0)
      setNetworkHistory((prev) => [
        ...prev.filter((p) => p.t >= cutoff),
        { t, speed, flow, fps: m.metrics?.total_fps ?? 0 },
      ])
    }, 1000)
    return () => clearInterval(id)
  }, [])

  // Road network (sandbox first, static fallback). Retry until loaded.
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout>
    const load = () =>
      loadRoadNetwork()
        .then((n) => !cancelled && setNetwork(n))
        .catch(() => {
          if (!cancelled) timer = setTimeout(load, 5000)
        })
    load()
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [])

  const setSubscription = useCallback(
    (ids: string[]) => {
      const uniq = Array.from(new Set(ids.filter(Boolean))).slice(0, 9)
      if (uniq.join() === subscription.current.join()) return
      subscription.current = uniq
      sendSub(tel.wsRef.current)
    },
    [tel.wsRef],
  )

  const value = useMemo<LiveCtx>(
    () => ({
      telemetry,
      trafficOnline: tel.online,
      sandbox,
      sandboxOnline: sb.online && !!sandbox,
      network,
      history,
      networkHistory,
      boxes,
      risks,
      setSubscription,
    }),
    [telemetry, tel.online, sandbox, sb.online, network, history, networkHistory, boxes, risks, setSubscription],
  )
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function useLive(): LiveCtx {
  const v = useContext(Ctx)
  if (!v) throw new Error('useLive outside LiveDataProvider')
  return v
}

/** setInterval that only runs while `enabled`. */
export function useInterval(fn: () => void, ms: number, enabled = true) {
  const ref = useRef(fn)
  ref.current = fn
  useEffect(() => {
    if (!enabled) return
    const id = setInterval(() => ref.current(), ms)
    return () => clearInterval(id)
  }, [ms, enabled])
}

export function useNow(ms = 1000): number {
  const [now, setNow] = useState(() => Date.now())
  useInterval(() => setNow(Date.now()), ms)
  return now
}
