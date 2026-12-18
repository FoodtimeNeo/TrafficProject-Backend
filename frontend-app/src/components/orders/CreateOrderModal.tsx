import { useState } from 'react'
import { Send } from 'lucide-react'
import { Modal } from '../hud'
import { WO_LEVEL_LABEL, WO_TYPE_LABEL } from '../../lib/format'
import { useLive } from '../../lib/live'
import { useToast, useWorkOrders } from '../../lib/workorders'
import type { WOLevel, WOType } from '../../lib/types'

export interface OrderDraft {
  type?: WOType
  level?: WOLevel
  title?: string
  description?: string
  camera_id?: string | null
  road_id?: string | null
}

export function CreateOrderModal({ draft, onClose, onCreated }: { draft: OrderDraft; onClose: () => void; onCreated?: (id: string) => void }) {
  const { network } = useLive()
  const { create } = useWorkOrders()
  const { push } = useToast()
  const [form, setForm] = useState({
    type: draft.type ?? 'manual',
    level: draft.level ?? 'medium',
    title: draft.title ?? '',
    description: draft.description ?? '',
    camera_id: draft.camera_id ?? '',
    road_id: draft.road_id ?? '',
    assignee: '',
  })
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const set = <K extends keyof typeof form>(k: K, v: (typeof form)[K]) => setForm((f) => ({ ...f, [k]: v }))

  const submit = async () => {
    if (!form.title.trim()) {
      setErr('请填写工单标题')
      return
    }
    setBusy(true)
    setErr('')
    try {
      const w = await create({
        type: form.type as WOType,
        level: form.level as WOLevel,
        title: form.title.trim(),
        description: form.description.trim(),
        camera_id: form.camera_id || null,
        road_id: form.road_id || null,
        assignee: form.assignee.trim(),
      })
      push({ title: '工单已创建', body: `${w.id}｜${w.title}`, tone: 'emerald' })
      onCreated?.(w.id)
      onClose()
    } catch (e) {
      setErr(e instanceof Error ? e.message : '创建失败')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Modal title="新建工单" onClose={onClose}>
      <div className="form-grid">
        <label>工单标题</label>
        <input className="cyber-input" value={form.title} maxLength={120} autoFocus onChange={(e) => set('title', e.target.value)} placeholder="例如：C06 跨河大桥疑似追尾" />
        <label>类型</label>
        <select className="cyber-input" value={form.type} onChange={(e) => set('type', e.target.value as WOType)}>
          {(Object.keys(WO_TYPE_LABEL) as WOType[]).map((t) => (
            <option key={t} value={t}>
              {WO_TYPE_LABEL[t]}
            </option>
          ))}
        </select>
        <label>优先级</label>
        <div className="seg" style={{ justifySelf: 'start' }}>
          {(['high', 'medium', 'low'] as WOLevel[]).map((l) => (
            <button key={l} data-active={form.level === l} onClick={() => set('level', l)}>
              {WO_LEVEL_LABEL[l]}
            </button>
          ))}
        </div>
        <label>关联摄像头</label>
        <select
          className="cyber-input"
          value={form.camera_id}
          onChange={(e) => {
            const cam = network?.cameras.find((c) => c.id === e.target.value)
            setForm((f) => ({ ...f, camera_id: e.target.value, road_id: cam?.primary_road ?? f.road_id }))
          }}
        >
          <option value="">无</option>
          {form.camera_id && !network?.cameras.some((c) => c.id === form.camera_id) && <option value={form.camera_id}>{form.camera_id}</option>}
          {network?.cameras.map((c) => (
            <option key={c.id} value={c.id}>
              {c.code} {c.name}
            </option>
          ))}
        </select>
        <label>关联路段</label>
        <select className="cyber-input" value={form.road_id} onChange={(e) => set('road_id', e.target.value)}>
          <option value="">无</option>
          {network?.roads.map((r) => (
            <option key={r.id} value={r.id}>
              {r.name}（{r.id}）
            </option>
          ))}
        </select>
        <label>处置人</label>
        <input className="cyber-input" value={form.assignee} maxLength={40} onChange={(e) => set('assignee', e.target.value)} placeholder="可留空，稍后分派" />
        <label style={{ alignSelf: 'start', paddingTop: 7 }}>描述</label>
        <textarea className="cyber-input" rows={4} maxLength={2000} value={form.description} onChange={(e) => set('description', e.target.value)} placeholder="现场情况、处置建议…" />
        {err && (
          <div className="full tone-rose" style={{ fontSize: 12, textAlign: 'right' }}>
            {err}
          </div>
        )}
        <div className="full" style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 4 }}>
          <button className="btn" data-tone="muted" onClick={onClose}>
            取消
          </button>
          <button className="btn" data-variant="solid" disabled={busy} onClick={submit}>
            <Send size={14} /> {busy ? '提交中…' : '提交工单'}
          </button>
        </div>
      </div>
    </Modal>
  )
}
