import type {
  PredictionWindow,
  RoadNetwork,
  StreamRisk,
  StreamSnapshot,
  WOLevel,
  WOStatus,
  WOType,
  WorkOrder,
  WorkOrderList,
  WorkOrderStats,
} from './types'

const trim = (s: string) => s.replace(/\/+$/, '')

/** yolobase origin. Empty = same origin (prod served by yolobase, dev via Vite proxy). */
export const TRAFFIC_BASE = trim(import.meta.env.VITE_TRAFFIC_API_BASE_URL ?? '')
/** Sandbox control-plane origin. */
export const SANDBOX_BASE = trim(
  import.meta.env.VITE_SANDBOX_API_BASE_URL ?? (import.meta.env.DEV ? '/sandbox-api' : 'http://127.0.0.1:8000'),
)

function wsUrl(base: string, path: string): string {
  if (/^https?:\/\//.test(base)) return base.replace(/^http/, 'ws') + path
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${location.host}${base}${path}`
}

export const TELEMETRY_WS = () => wsUrl(TRAFFIC_BASE, '/ws/telemetry')
export const SANDBOX_WS = () =>
  import.meta.env.DEV && !import.meta.env.VITE_SANDBOX_API_BASE_URL
    ? wsUrl('', '/sandbox-ws/console')
    : wsUrl(SANDBOX_BASE, '/ws/console')

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message)
  }
}

async function request<T>(url: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), init?.timeoutMs ?? 6000)
  try {
    const res = await fetch(url, {
      ...init,
      signal: ctrl.signal,
      headers: init?.body ? { 'Content-Type': 'application/json', ...init?.headers } : init?.headers,
    })
    if (!res.ok) {
      let detail = res.statusText
      try {
        const j = await res.json()
        detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail ?? j)
      } catch {
        /* ignore */
      }
      throw new ApiError(res.status, detail)
    }
    return (await res.json()) as T
  } finally {
    clearTimeout(timer)
  }
}

const qs = (params: Record<string, string | number | undefined | null>) => {
  const u = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== null && v !== '') u.set(k, String(v))
  const s = u.toString()
  return s ? `?${s}` : ''
}

// ---------------- traffic (yolobase) ----------------
export const traffic = {
  frameUrl: (id: string, opts: { overlay?: boolean; style?: string; t?: number } = {}) =>
    `${TRAFFIC_BASE}/api/v1/streams/${encodeURIComponent(id)}/frame.jpg${qs({
      overlay: opts.overlay ? 'true' : 'false',
      style: opts.style,
      _: opts.t,
    })}`,
  mjpegUrl: (id: string, opts: { overlay?: boolean; style?: string; fps?: number } = {}) =>
    `${TRAFFIC_BASE}/api/v1/streams/${encodeURIComponent(id)}/mjpeg${qs({
      overlay: opts.overlay ? 'true' : 'false',
      style: opts.style,
      fps: opts.fps,
    })}`,
  boxes: (id: string) =>
    request<StreamSnapshot & { prediction_window: PredictionWindow }>(
      `${TRAFFIC_BASE}/api/v1/streams/${encodeURIComponent(id)}/boxes`,
    ),
  risk: (id: string) => request<StreamRisk>(`${TRAFFIC_BASE}/api/v1/streams/${encodeURIComponent(id)}/risk`),
  risks: () => request<{ streams: Record<string, StreamRisk>; reference: unknown }>(`${TRAFFIC_BASE}/api/v1/risks`),
}

// ---------------- work orders ----------------
export interface WOQuery {
  status?: string
  level?: string
  type?: string
  source?: string
  q?: string
  limit?: number
}

export interface WOCreate {
  type: WOType
  level: WOLevel
  title: string
  description?: string
  camera_id?: string | null
  road_id?: string | null
  assignee?: string
}

export interface WOPatch {
  status?: WOStatus
  level?: WOLevel
  assignee?: string
  note?: string
}

const WO = `${TRAFFIC_BASE}/api/v1/work-orders`
export const workOrders = {
  list: (q: WOQuery = {}) => request<WorkOrderList>(`${WO}${qs({ limit: 500, ...q })}`),
  stats: () => request<WorkOrderStats>(`${WO}/stats`),
  create: (body: WOCreate) =>
    request<WorkOrder>(WO, { method: 'POST', body: JSON.stringify({ ...body, by: 'operator' }) }),
  update: (id: string, body: WOPatch) =>
    request<WorkOrder>(`${WO}/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify({ ...body, by: 'operator' }),
    }),
}

// ---------------- sandbox / road network ----------------
export const sandbox = {
  network: () => request<RoadNetwork>(`${SANDBOX_BASE}/api/network`, { timeoutMs: 2500 }),
  snapshotUrl: (camId: string, t?: number) =>
    `${SANDBOX_BASE}/api/cameras/${encodeURIComponent(camId)}/snapshot.jpg${qs({ t })}`,
}

/** Road network: sandbox live copy first, bundled static copy as fallback. */
export async function loadRoadNetwork(): Promise<RoadNetwork> {
  try {
    return await sandbox.network()
  } catch {
    return request<RoadNetwork>('/assets/data/road_network.json')
  }
}
