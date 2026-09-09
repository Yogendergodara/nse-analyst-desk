import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type RelatedStocks as RelatedData } from '../lib/api'
import { Card } from './ui'

/**
 * What else to look at, split by *why*.
 *
 * Three kinds of relatedness, deliberately not merged into one list, because
 * they mean different things to whoever is reading:
 *
 * - **Same sector** — a category. Cheap and often the least useful.
 * - **Correlated** — a risk fact, not a suggestion. Two names at 0.8 are one
 *   position held twice, and someone browsing from one to the other should be
 *   told that *before* they buy both.
 * - **Lead-lag** — the only one of the three that is predictive, and the only
 *   one that had to survive correction for the number of pairs tested.
 *
 * An empty lead-lag list is the usual and correct outcome. It is labelled as
 * such rather than left blank, because a blank panel reads as broken.
 */
export function RelatedStocks({ symbol }: { symbol: string }) {
  const [data, setData] = useState<RelatedData | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let live = true
    setLoading(true)
    api
      .related(symbol)
      .then((d) => live && setData(d))
      .catch(() => live && setData(null))
      .finally(() => live && setLoading(false))
    return () => {
      live = false
    }
  }, [symbol])

  if (loading) {
    return (
      <Card title="Related">
        <p className="text-xs text-slate-500">looking for related names…</p>
      </Card>
    )
  }

  if (!data) return null

  const chip = (s: string, name: string) => (
    <Link
      key={s}
      to={`/stock/${s}`}
      title={name}
      className="rounded border border-edge bg-ink-900 px-2 py-1 text-[11px] text-slate-300 transition hover:border-accent hover:text-accent"
    >
      {s}
    </Link>
  )

  return (
    <Card title="Related" subtitle="Grouped by why, because the three mean different things">
      <div className="space-y-4">
        {/* ------------------------------------------------- lead-lag */}
        <div>
          <div className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
            Lead–lag
            <span className="ml-2 normal-case tracking-normal text-slate-700">
              the only predictive one
            </span>
          </div>
          {data.lead_lag.length ? (
            <ul className="space-y-1">
              {data.lead_lag.map((l, i) => (
                <li key={`${l.symbol}-${l.direction}-${i}`} className="text-[11px]">
                  <Link
                    to={`/stock/${l.symbol}`}
                    className="text-accent hover:underline"
                  >
                    {l.symbol}
                  </Link>
                  <span className="text-slate-500">
                    {' '}
                    {l.direction === 'leads' ? 'leads this by' : 'follows this by'}{' '}
                    {l.lag_days}d
                  </span>
                  <span className="tabular ml-1 text-slate-600">
                    (r {l.correlation >= 0 ? '+' : ''}
                    {l.correlation.toFixed(2)})
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-[11px] text-slate-600">
              None. No pair survived correction for the number tested — the usual and
              correct outcome.
            </p>
          )}
        </div>

        {/* ------------------------------------------------- correlated */}
        {data.correlated.length > 0 && (
          <div>
            <div className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
              Moves with
              <span className="ml-2 normal-case tracking-normal text-slate-700">
                a concentration fact, not a suggestion
              </span>
            </div>
            <ul className="space-y-1">
              {data.correlated.map((c) => (
                <li key={c.symbol} className="flex items-baseline gap-2 text-[11px]">
                  <Link
                    to={`/stock/${c.symbol}`}
                    className="text-accent hover:underline"
                    title={c.name}
                  >
                    {c.symbol}
                  </Link>
                  <span
                    className={`tabular ${
                      c.concentration_risk ? 'text-warn' : 'text-slate-500'
                    }`}
                  >
                    {c.correlation >= 0 ? '+' : ''}
                    {c.correlation.toFixed(2)}
                  </span>
                  <span
                    className={c.concentration_risk ? 'text-warn' : 'text-slate-600'}
                  >
                    {c.note}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* ------------------------------------------------- sector */}
        {data.same_sector.length > 0 && (
          <div>
            <div className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-600">
              Same sector
            </div>
            <div className="flex flex-wrap gap-1.5">
              {data.same_sector.map((s) => chip(s.symbol, s.name))}
            </div>
          </div>
        )}
      </div>
    </Card>
  )
}
