import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Card, Empty, Stat } from '../components/ui'

const AGENTS = [
  'technical', 'fundamental', 'news', 'macro', 'risk',
  'research', 'chief', 'critic', 'scorer',
]

export default function McpConsole() {
  const [data, setData] = useState<any>(null)
  const [metrics, setMetrics] = useState<any>(null)
  const [agent, setAgent] = useState('technical')
  const [perms, setPerms] = useState<any>(null)

  useEffect(() => {
    api.mcpServers().then(setData).catch(() => {})
    const load = () => api.metrics().then(setMetrics).catch(() => {})
    load()
    const t = setInterval(load, 10000)
    return () => clearInterval(t)
  }, [])

  useEffect(() => { api.mcpPermissions(agent).then(setPerms).catch(() => {}) }, [agent])

  if (!data) return <Card><Empty message="loading…" /></Card>

  const totalTools = data.servers.reduce((a: number, s: any) => a + s.tool_count, 0)
  const writeTools = data.servers.reduce((a: number, s: any) => a + s.write_tools.length, 0)

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">MCP Console</h1>
        <p className="text-xs text-slate-500">
          Agents reach data only through these servers, and only the ones their mandate allows.
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        <Card><Stat label="Servers" value={String(data.servers.length)} /></Card>
        <Card><Stat label="Tools" value={String(totalTools)} /></Card>
        <Card><Stat label="Write tools" value={String(writeTools)} sub="everything else is read-only" tone="warn" /></Card>
        <Card>
          <Stat
            label="Validator rejections"
            value={
              metrics?.gauges?.['alphadesk_validator_rejection_rate'] !== undefined
                ? `${(metrics.gauges['alphadesk_validator_rejection_rate'] * 100).toFixed(1)}%`
                : '—'
            }
            sub="claims thrown away"
            tone="bull"
          />
        </Card>
      </div>

      <Card title="Permission matrix">
        <div className="mb-3 flex flex-wrap gap-1.5">
          {AGENTS.map((a) => (
            <button
              key={a}
              onClick={() => setAgent(a)}
              className={`rounded px-2.5 py-1 text-xs capitalize transition ${
                agent === a
                  ? 'bg-ink-600 text-white'
                  : 'border border-edge text-slate-400 hover:bg-ink-700'
              }`}
            >
              {a}
            </button>
          ))}
        </div>

        {perms && (
          <div className="grid gap-6 md:grid-cols-2">
            <div>
              <h3 className="mb-2 text-[10px] uppercase tracking-wider text-bull">
                Reachable ({perms.allowed.length})
              </h3>
              <ul className="max-h-64 space-y-1 overflow-y-auto text-xs">
                {perms.allowed.map((t: any, i: number) => (
                  <li key={i} className="flex justify-between border-b border-edge/40 pb-1">
                    <span className="text-slate-300">
                      {t.server}<span className="text-slate-600">.</span>{t.tool}
                    </span>
                    <span className={t.writes ? 'text-warn' : 'text-slate-600'}>
                      {t.writes ? 'write' : 'read'}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <h3 className="mb-2 text-[10px] uppercase tracking-wider text-bear">
                Blocked ({perms.blocked.length})
              </h3>
              <ul className="max-h-64 space-y-1 overflow-y-auto text-xs">
                {perms.blocked.slice(0, 40).map((t: any, i: number) => (
                  <li key={i} className="border-b border-edge/40 pb-1">
                    <span className="text-slate-500">
                      {t.server}<span className="text-slate-700">.</span>{t.tool}
                    </span>
                    <div className="text-[10px] text-slate-700">{t.reason}</div>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}

        <p className="mt-4 text-[11px] leading-relaxed text-slate-600">
          Independence is a design requirement, not an accident: if every analyst could see
          everything, the five scores would collapse into one opinion and the accuracy-weighted
          fusion would be measuring nothing.
        </p>
      </Card>

      <Card title="Tool catalogue">
        <div className="space-y-4">
          {data.servers.map((s: any) => (
            <div key={s.server}>
              <div className="mb-1.5 flex items-baseline gap-2">
                <span className="font-medium text-accent">{s.server}</span>
                <span className="text-[11px] text-slate-600">{s.description}</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {s.tools.map((t: any) => (
                  <span
                    key={t.name}
                    title={t.description}
                    className={`rounded border px-2 py-0.5 text-[11px] ${
                      t.writes
                        ? 'border-warn/40 text-warn'
                        : 'border-edge text-slate-400'
                    }`}
                  >
                    {t.name}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </Card>

      {metrics && (
        <Card title="Latency (p50 / p95 / p99, ms)">
          {Object.keys(metrics.latency_ms || {}).length === 0 ? (
            <Empty message="No timings recorded yet — run an analysis cycle." />
          ) : (
            <table className="w-full text-xs">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr className="border-b border-edge">
                  <th className="pb-2 text-left font-medium">Stage</th>
                  <th className="pb-2 text-right font-medium">n</th>
                  <th className="pb-2 text-right font-medium">mean</th>
                  <th className="pb-2 text-right font-medium">p50</th>
                  <th className="pb-2 text-right font-medium">p95</th>
                  <th className="pb-2 text-right font-medium">p99</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries<any>(metrics.latency_ms).map(([name, v]) => (
                  <tr key={name} className="border-b border-edge/40 last:border-0">
                    <td className="py-1.5 text-slate-300">
                      {name.replace('alphadesk_', '').replace(/_/g, ' ')}
                    </td>
                    <td className="tabular py-1.5 text-right text-slate-500">{v.count}</td>
                    <td className="tabular py-1.5 text-right text-slate-400">{v.mean}</td>
                    <td className="tabular py-1.5 text-right text-slate-300">{v.p50}</td>
                    <td className="tabular py-1.5 text-right text-slate-300">{v.p95}</td>
                    <td className="tabular py-1.5 text-right text-slate-400">{v.p99}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Card>
      )}
    </div>
  )
}
