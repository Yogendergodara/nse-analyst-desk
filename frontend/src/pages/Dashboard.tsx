import { useEffect, useMemo, useState } from 'react'
import { api, type CycleResult, type Notification, type PortfolioRisk } from '../lib/api'
import { useStream } from '../lib/ws'
import { ActionChip, Button, Card, Empty, Meter, Pct, Stat, SymbolLink } from '../components/ui'

const AGENTS = ['technical', 'fundamental', 'news', 'macro', 'risk']

export default function Dashboard() {
  const [cycle, setCycle] = useState<CycleResult | null>(null)
  const [risk, setRisk] = useState<PortfolioRisk | null>(null)
  const [alerts, setAlerts] = useState<Notification[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const symbols = useMemo(() => (cycle?.picks || []).map((p) => p.symbol), [cycle])
  const { quotes, connected, progress } = useStream(symbols)

  const load = async () => {
    try {
      const [c, p, n] = await Promise.all([
        api.picks().catch(() => null),
        api.portfolio().catch(() => null),
        api.notifications().catch(() => null),
      ])
      if (c) setCycle(c)
      if (p) setRisk(p.risk)
      if (n) setAlerts(n.items.slice(0, 6))
    } catch (e: any) {
      setError(e.message)
    }
  }

  useEffect(() => {
    load()
    const t = setInterval(load, 20000)
    return () => clearInterval(t)
  }, [])

  const runCycle = async () => {
    setBusy(true)
    setError(null)
    try {
      setCycle(await api.runCycle())
      await load()
    } catch (e: any) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const totalMs = cycle
    ? Object.values(cycle.stage_timings_ms).reduce((a, b) => a + b, 0)
    : 0

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-semibold text-white">Dashboard</h1>
          <p className="text-xs text-slate-500">
            {connected ? 'live quotes streaming' : 'reconnecting…'} · regime{' '}
            <span className="text-slate-300">{cycle?.regime ?? '—'}</span>
          </p>
        </div>
        <Button onClick={runCycle} busy={busy}>
          Run analysis cycle
        </Button>
      </div>

      {error && (
        <div className="rounded border border-bear/40 bg-bear/10 px-4 py-2 text-sm text-bear">
          {error}
        </div>
      )}

      {busy && (
        <Card title="Analyst progress">
          <div className="flex flex-wrap gap-2">
            {AGENTS.map((a) => {
              const s = progress[a] || 'pending'
              const tone =
                s === 'done'
                  ? 'border-bull/40 text-bull'
                  : s === 'running'
                    ? 'border-accent/40 text-accent'
                    : 'border-edge text-slate-500'
              return (
                <span key={a} className={`rounded border px-2 py-1 text-xs capitalize ${tone}`}>
                  {a} · {s}
                </span>
              )
            })}
          </div>
        </Card>
      )}

      <div className="grid gap-4 md:grid-cols-4">
        <Card>
          <Stat
            label="Funnel"
            value={cycle ? `${cycle.screened} → ${cycle.ranked} → ${cycle.picks.length}` : '—'}
            sub={cycle ? `from ${cycle.universe_size} symbols` : 'no cycle yet'}
          />
        </Card>
        <Card>
          <Stat
            label="Cycle latency"
            value={totalMs ? `${(totalMs / 1000).toFixed(2)}s` : '—'}
            sub="budget 5.00s"
            tone={totalMs && totalMs < 5000 ? 'bull' : totalMs ? 'warn' : 'neutral'}
          />
        </Card>
        <Card>
          <Stat
            label="Hallucination rate"
            value={
              cycle ? `${((cycle.agent_stats.validator_rejection_rate ?? 0) * 100).toFixed(1)}%` : '—'
            }
            sub="claims rejected by validator"
            tone="bull"
          />
        </Card>
        <Card>
          <Stat
            label="Book P&L"
            value={risk ? `${risk.pnl_pct > 0 ? '+' : ''}${risk.pnl_pct.toFixed(2)}%` : '—'}
            sub={
              risk
                ? risk.var_95 !== null && risk.beta !== null
                  ? `VaR95 ${risk.var_95}% · β ${risk.beta}`
                  : 'insufficient history'
                : 'no positions'
            }
            tone={risk && risk.pnl_pct >= 0 ? 'bull' : 'bear'}
          />
        </Card>
      </div>

      {cycle?.degraded && (
        <div className="rounded border border-warn/40 bg-warn/10 px-4 py-2 text-sm text-warn">
          Degraded: {cycle.degraded_reason}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Top picks" className="lg:col-span-2">
          {!cycle?.picks.length ? (
            <Empty
              message="No cycle has run yet."
              action={<Button onClick={runCycle} busy={busy}>Run the first cycle</Button>}
            />
          ) : (
            <table className="w-full text-sm">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr className="border-b border-edge">
                  <th className="pb-2 text-left font-medium">#</th>
                  <th className="pb-2 text-left font-medium">Symbol</th>
                  <th className="pb-2 text-left font-medium">Action</th>
                  <th className="pb-2 text-right font-medium">LTP</th>
                  <th className="pb-2 text-right font-medium">Conviction</th>
                  <th className="pb-2 text-right font-medium">R:R</th>
                </tr>
              </thead>
              <tbody>
                {cycle.picks.map((p) => {
                  const q = quotes[p.symbol]
                  return (
                    <tr key={p.symbol} className="border-b border-edge/50 last:border-0">
                      <td className="py-2 text-slate-600">{p.rank}</td>
                      <td className="py-2">
                        <SymbolLink symbol={p.symbol} />
                        <div className="text-[10px] text-slate-600">{p.sector}</div>
                      </td>
                      <td className="py-2">
                        <ActionChip action={p.action} />
                      </td>
                      <td className="tabular py-2 text-right">
                        {q ? q.ltp.toFixed(2) : p.entry_high.toFixed(2)}
                        {q && (
                          <div className="text-[10px]">
                            <Pct value={q.change_pct} />
                          </div>
                        )}
                      </td>
                      <td className="py-2 text-right">
                        <div className="tabular text-slate-200">{p.conviction.toFixed(0)}</div>
                        <div className="mt-1 w-16 ml-auto">
                          <Meter value={p.conviction} />
                        </div>
                      </td>
                      <td className="tabular py-2 text-right text-slate-300">
                        {p.risk_reward.toFixed(2)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </Card>

        <Card title="Recent alerts">
          {!alerts.length ? (
            <Empty message="No alerts yet." />
          ) : (
            <ul className="space-y-2.5">
              {alerts.map((a) => (
                <li key={a.id} className="border-b border-edge/50 pb-2 last:border-0">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        a.severity === 'CRITICAL'
                          ? 'bg-bear'
                          : a.severity === 'HIGH'
                            ? 'bg-warn'
                            : 'bg-accent'
                      }`}
                    />
                    <span className="text-xs font-medium text-slate-200">{a.title}</span>
                  </div>
                  <p className="mt-0.5 pl-3.5 text-[11px] leading-snug text-slate-500">{a.body}</p>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      {cycle && (
        <Card title="Stage timings">
          <div className="flex flex-wrap gap-4 text-xs">
            {Object.entries(cycle.stage_timings_ms).map(([stage, ms]) => (
              <div key={stage}>
                <div className="text-[10px] uppercase tracking-wider text-slate-600">
                  {stage.replace(/_/g, ' ')}
                </div>
                <div className="tabular text-slate-300">{ms.toFixed(0)} ms</div>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}
