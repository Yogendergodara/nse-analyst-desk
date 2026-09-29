import { useEffect, useState } from 'react'
import { api, type PortfolioRisk, type SystemStatus } from '../lib/api'
import { KillSwitchPanel } from '../components/KillSwitch'
import { Card, Empty, Meter, Stat } from '../components/ui'

/** Above this share in one sector the bar turns amber. A prompt to look, not a limit. */
const CONCENTRATION_WARN_PCT = 40

/**
 * Risk Center (FR-805).
 *
 * Every number here comes from the backend; nothing is computed in the browser.
 * `null` is rendered as "insufficient history", never as 0 — a book too new to
 * measure must not read as the safest book on the desk.
 */
export default function RiskCenter() {
  const [risk, setRisk] = useState<PortfolioRisk | null>(null)
  const [status, setStatus] = useState<SystemStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loaded, setLoaded] = useState(false)

  useEffect(() => {
    let live = true
    Promise.all([api.portfolio(), api.status()])
      .then(([p, s]) => {
        if (!live) return
        setRisk(p.risk)
        setStatus(s)
      })
      .catch((err) => live && setError(err?.message ?? 'Could not load risk data.'))
      .finally(() => live && setLoaded(true))
    return () => {
      live = false
    }
  }, [])

  const concentration = risk
    ? Object.entries(risk.concentration).sort((a, b) => b[1] - a[1])
    : []
  const ingest = status?.ingest_quality
  const model = status?.ranker_model

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">Risk Center</h1>
        <p className="text-xs text-slate-500">
          How much of the book could be lost, where it is concentrated, and the controls that
          stop new recommendations. Advisory only — nothing here places an order.
        </p>
      </div>

      {error && (
        <div role="alert" className="rounded-md border border-bear/40 bg-bear/10 px-4 py-2 text-xs text-bear">
          {error}
        </div>
      )}

      {!loaded && !error && <p className="text-xs text-slate-500">loading…</p>}

      {loaded && !error && risk && (
        <>
          {risk.total_invested === 0 ? (
            <Card title="Portfolio risk">
              <Empty message="No open positions, so there is no portfolio risk to measure." />
            </Card>
          ) : (
            <div className="grid gap-4 md:grid-cols-4">
              <Card>
                <Stat
                  label="VaR 95%"
                  value={risk.var_95 !== null ? `${risk.var_95}%` : '—'}
                  sub={risk.var_95 !== null ? 'one-day historical' : 'insufficient history'}
                  tone="warn"
                />
              </Card>
              <Card>
                <Stat
                  label="CVaR 95%"
                  value={risk.cvar_95 !== null ? `${risk.cvar_95}%` : '—'}
                  sub={risk.cvar_95 !== null ? 'average of the worst 5%' : 'insufficient history'}
                  tone="warn"
                />
              </Card>
              <Card>
                <Stat
                  label="Beta"
                  value={risk.beta !== null ? risk.beta.toFixed(2) : '—'}
                  sub={risk.beta !== null ? 'versus the index' : 'insufficient history'}
                />
              </Card>
              <Card>
                <Stat
                  label="Max drawdown"
                  value={risk.max_drawdown !== null ? `${risk.max_drawdown}%` : '—'}
                  sub={risk.max_drawdown !== null ? 'over the measured window' : 'insufficient history'}
                  tone={risk.max_drawdown !== null && risk.max_drawdown < -15 ? 'bear' : 'neutral'}
                />
              </Card>
            </div>
          )}

          {risk.warnings.length > 0 && (
            <Card title="Warnings">
              <ul className="space-y-1 text-xs text-warn">
                {risk.warnings.map((w, i) => (
                  <li key={i}>• {w}</li>
                ))}
              </ul>
            </Card>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            <Card title="Sector concentration">
              {!concentration.length ? (
                <Empty message="No exposure." />
              ) : (
                <ul className="space-y-2.5">
                  {concentration.map(([sector, pct]) => (
                    <li key={sector}>
                      <div className="mb-1 flex justify-between text-xs">
                        <span className="text-slate-300">{sector}</span>
                        <span
                          className={`tabular ${pct > CONCENTRATION_WARN_PCT ? 'text-warn' : 'text-slate-400'}`}
                        >
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <Meter value={pct} max={100} />
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card title="Most correlated holdings" subtitle="Two names that move together are one bet, not two">
              {!risk.top_correlations.length ? (
                <Empty message="No correlated pairs to report (or too little history to measure)." />
              ) : (
                <table className="w-full text-sm">
                  <tbody>
                    {risk.top_correlations.map((c) => (
                      <tr key={`${c.a}-${c.b}`} className="border-b border-edge/50 last:border-0">
                        <td className="py-2 text-slate-300">
                          {c.a} · {c.b}
                        </td>
                        <td
                          className={`tabular py-2 text-right ${c.correlation > 0.8 ? 'text-warn' : 'text-slate-400'}`}
                        >
                          {c.correlation.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </Card>
          </div>
        </>
      )}

      {loaded && !error && status && (
        <Card title="Safeguards on the desk">
          <div className="grid gap-4 md:grid-cols-3">
            <Stat
              label="Publication"
              value={status.kill_switch?.engaged ? 'HALTED' : 'Running'}
              sub={status.kill_switch?.engaged ? (status.kill_switch.reason ?? undefined) : undefined}
              tone={status.kill_switch?.engaged ? 'bear' : 'bull'}
            />
            <Stat
              label="Ranking model"
              value={model ? (model.influencing ? model.stage : 'factors only') : '—'}
              sub={
                model
                  ? model.influencing
                    ? `blend weight ${model.weight}`
                    : 'no trained model is influencing rankings'
                  : 'not reported'
              }
            />
            <Stat
              label="Data quality"
              value={ingest ? `${Object.keys(ingest).length} counters` : '—'}
              sub={
                ingest
                  ? Object.entries(ingest)
                      .slice(0, 3)
                      .map(([k, v]) => `${k} ${v}`)
                      .join(' · ')
                  : 'not reported'
              }
            />
          </div>
        </Card>
      )}

      <KillSwitchPanel />
    </div>
  )
}
