import { useEffect, useState } from 'react'
import { api, type Notification } from '../lib/api'
import { Card, Empty, Stat } from '../components/ui'

const SEVERITY: Record<string, string> = {
  CRITICAL: 'border-bear/40 bg-bear/10 text-bear',
  HIGH: 'border-warn/40 bg-warn/10 text-warn',
  MEDIUM: 'border-accent/40 bg-accent/10 text-accent',
  LOW: 'border-edge bg-ink-700 text-slate-400',
}

export default function Notifications() {
  const [items, setItems] = useState<Notification[]>([])
  const [stats, setStats] = useState<any>(null)
  const [suppressed, setSuppressed] = useState<any[]>([])

  const load = () =>
    api
      .notifications()
      .then((d) => {
        setItems(d.items)
        setStats(d.stats)
        setSuppressed(d.suppressed_recent)
      })
      .catch(() => {})

  useEffect(() => {
    load()
    const t = setInterval(load, 10000)
    return () => clearInterval(t)
  }, [])

  const markRead = async (id: string) => {
    await api.markRead(id)
    load()
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">Alerts</h1>
        <p className="text-xs text-slate-500">
          Triggers fire on state transitions only — a verdict that has not changed does not
          re-notify.
        </p>
      </div>

      {stats && (
        <div className="grid gap-4 md:grid-cols-4">
          <Card><Stat label="Unread" value={String(stats.unread)} /></Card>
          <Card><Stat label="Total sent" value={String(stats.total)} /></Card>
          <Card>
            <Stat
              label="Suppressed"
              value={String(stats.suppressed)}
              sub="deduped or throttled"
              tone="warn"
            />
          </Card>
          <Card>
            <Stat
              label="Critical"
              value={String(stats.by_severity?.CRITICAL ?? 0)}
              tone="bear"
            />
          </Card>
        </div>
      )}

      <Card title="Inbox">
        {!items.length ? (
          <Empty message="Nothing unread." />
        ) : (
          <ul className="space-y-2">
            {items.map((n) => (
              <li
                key={n.id}
                className={`rounded border px-3 py-2.5 ${SEVERITY[n.severity] || SEVERITY.LOW}`}
              >
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] font-semibold uppercase tracking-wider">
                        {n.severity}
                      </span>
                      <span className="text-sm font-medium text-slate-100">{n.title}</span>
                    </div>
                    <p className="mt-1 text-xs leading-snug text-slate-400">{n.body}</p>
                    <p className="mt-1 text-[10px] text-slate-600">
                      {n.trigger_type} · {new Date(n.created_at).toLocaleString()}
                    </p>
                  </div>
                  <button
                    onClick={() => markRead(n.id)}
                    className="shrink-0 text-[11px] text-slate-500 hover:text-slate-300"
                  >
                    mark read
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>

      {suppressed.length > 0 && (
        <Card title="Recently suppressed">
          <p className="mb-2 text-[11px] text-slate-600">
            Suppressions are recorded with a reason rather than dropped silently.
          </p>
          <ul className="space-y-1 text-xs">
            {suppressed.map((s, i) => (
              <li key={i} className="flex justify-between border-b border-edge/40 pb-1 last:border-0">
                <span className="text-slate-400">
                  {s.symbol || 'portfolio'} · {s.trigger}
                </span>
                <span className="text-slate-600">{s.reason}</span>
              </li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  )
}
