import { useEffect, useMemo, useState } from 'react'
import {
  api,
  type PortfolioRisk,
  type PositionHealth,
  type UnpricedPosition,
} from '../lib/api'
import { useStream } from '../lib/ws'
import { Button, Card, Empty, Meter, Money, Pct, Stat, SymbolLink, VerdictChip } from '../components/ui'

export default function Portfolio() {
  const [positions, setPositions] = useState<PositionHealth[]>([])
  const [unpriced, setUnpriced] = useState<UnpricedPosition[]>([])
  const [risk, setRisk] = useState<PortfolioRisk | null>(null)
  const [counts, setCounts] = useState<Record<string, number>>({})
  const [form, setForm] = useState({ symbol: '', qty: '', avg_price: '', stop_loss: '' })
  const [busy, setBusy] = useState(false)
  const [addError, setAddError] = useState<string | null>(null)
  const [removing, setRemoving] = useState<string | null>(null)
  // Tracks whether the current avg_price came from the live-price lookup
  // below rather than the user's own typing, so a manual edit is never
  // silently clobbered by a later fetch for the same symbol.
  const [priceIsAuto, setPriceIsAuto] = useState(false)
  const [priceLoading, setPriceLoading] = useState(false)

  const symbols = useMemo(() => positions.map((p) => p.symbol), [positions])
  const { quotes, portfolioHealth } = useStream(symbols)

  const load = () =>
    api
      .portfolio()
      .then((d) => {
        setPositions(d.positions)
        setUnpriced(d.unpriced ?? [])
        setRisk(d.risk)
        setCounts(d.counts)
      })
      .catch(() => {})

  useEffect(() => {
    load()
    // Fallback only — the backend's health loop (app.py `_health_loop`) pushes
    // an update over `portfolio.health` on every recompute, so a stop-loss
    // breach or verdict change reaches this page without waiting on the poll.
    const t = setInterval(load, 15000)
    return () => clearInterval(t)
  }, [])

  // A pushed recompute replaces the health fields for positions it covers.
  // It never includes unpriced holdings or portfolio-level risk, so those stay
  // whatever the last REST load carried until that comes round again.
  useEffect(() => {
    if (!portfolioHealth) return
    setPositions((prev) => {
      const byId = new Map(portfolioHealth.map((h: PositionHealth) => [h.position_id, h]))
      return prev.map((p) => byId.get(p.position_id) ?? p)
    })
  }, [portfolioHealth])

  // Auto-fill the average price from the live market price once a full
  // symbol has been typed, so adding a holding does not require looking the
  // price up elsewhere first. Debounced so it fires once typing settles, not
  // on every keystroke, and it never overwrites a price the user typed
  // themselves for this symbol.
  useEffect(() => {
    const symbol = form.symbol.trim().toUpperCase()
    if (!symbol) return
    const t = setTimeout(async () => {
      setPriceLoading(true)
      try {
        const { ltp } = await api.price(symbol)
        setForm((prev) =>
          prev.symbol.trim().toUpperCase() === symbol && (prev.avg_price === '' || priceIsAuto)
            ? { ...prev, avg_price: String(ltp) }
            : prev,
        )
        setPriceIsAuto(true)
      } catch {
        // Unknown or unpriceable symbol - leave whatever the user has typed
        // alone and let the qty/price validation on submit catch it.
      } finally {
        setPriceLoading(false)
      }
    }, 400)
    return () => clearTimeout(t)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [form.symbol])

  const remove = async (id: string, symbol: string) => {
    // Closing a position is not undoable from here, and the row carries no
    // other confirmation, so ask once rather than lose a holding to a stray
    // click on a dense table.
    if (!window.confirm(`Remove ${symbol} from your portfolio?`)) return
    setRemoving(id)
    try {
      await api.deletePosition(id)
      await load()
    } catch (err: any) {
      setAddError(err?.message ?? `${symbol} could not be removed.`)
    } finally {
      setRemoving(null)
    }
  }

  const add = async () => {
    if (!form.symbol || !form.qty || !form.avg_price) {
      setAddError('Symbol, quantity and average price are all required.')
      return
    }
    setBusy(true)
    setAddError(null)
    try {
      await api.addPosition({
        symbol: form.symbol.toUpperCase(),
        qty: Number(form.qty),
        avg_price: Number(form.avg_price),
        stop_loss: form.stop_loss ? Number(form.stop_loss) : undefined,
      })
      setForm({ symbol: '', qty: '', avg_price: '', stop_loss: '' })
      setPriceIsAuto(false)
      await load()
    } catch (err: any) {
      // There was no catch here at all, so a rejected add failed in complete
      // silence — the form simply cleared its busy state and nothing appeared.
      setAddError(err?.message ?? 'The position could not be added.')
    } finally {
      setBusy(false)
    }
  }

  const top = risk
    ? Object.entries(risk.concentration).sort((a, b) => b[1] - a[1])[0]
    : undefined

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">Portfolio</h1>
        <p className="text-xs text-slate-500">
          {counts.total ?? 0} positions · {counts.paper ?? 0} auto-tracked from published picks
          {(counts.unpriced ?? 0) > 0 && (
            <span className="text-amber-500/90"> · {counts.unpriced} not priced</span>
          )}
        </p>
      </div>

      {risk && (
        <div className="grid gap-4 md:grid-cols-5">
          <Card>
            <Stat
              label="Invested"
              value={`₹${(risk.total_invested / 100000).toFixed(2)}L`}
              sub={`now ₹${(risk.current_value / 100000).toFixed(2)}L`}
            />
          </Card>
          <Card>
            <Stat
              label="P&L"
              value={`${risk.pnl_pct > 0 ? '+' : ''}${risk.pnl_pct.toFixed(2)}%`}
              sub={`₹${risk.pnl_abs.toLocaleString('en-IN', { maximumFractionDigits: 0 })}`}
              tone={risk.pnl_pct >= 0 ? 'bull' : 'bear'}
            />
          </Card>
          <Card>
            <Stat
              label="VaR 95%"
              value={risk.var_95 !== null ? `${risk.var_95}%` : '—'}
              sub={risk.cvar_95 !== null ? `CVaR ${risk.cvar_95}%` : 'insufficient history'}
              tone="warn"
            />
          </Card>
          <Card>
            <Stat
              label="Beta"
              value={risk.beta !== null ? risk.beta.toFixed(2) : '—'}
              sub={risk.max_drawdown !== null ? `max DD ${risk.max_drawdown}%` : 'insufficient history'}
            />
          </Card>
          <Card>
            <Stat
              label="Top sector"
              value={top ? `${top[1].toFixed(0)}%` : '—'}
              sub={top ? top[0] : 'no exposure'}
              tone={top && top[1] > 40 ? 'warn' : 'neutral'}
            />
          </Card>
        </div>
      )}

      {risk && risk.warnings.length > 0 && (
        <Card title="Risk warnings">
          <ul className="space-y-1 text-xs text-warn">
            {risk.warnings.map((w, i) => (
              <li key={i}>• {w}</li>
            ))}
          </ul>
        </Card>
      )}

      <Card title="Positions">
        {!positions.length ? (
          <Empty message="No positions. Run an analysis cycle to auto-track published picks, or add one below." />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[900px] text-sm">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr className="border-b border-edge">
                  <th className="pb-2 text-left font-medium">Symbol</th>
                  <th className="pb-2 text-right font-medium">Qty</th>
                  <th className="pb-2 text-right font-medium">Avg</th>
                  <th className="pb-2 text-right font-medium">LTP</th>
                  <th className="pb-2 text-right font-medium">P&L</th>
                  <th className="pb-2 text-right font-medium">Net of costs</th>
                  <th className="pb-2 text-left font-medium">Health</th>
                  <th className="pb-2 text-left font-medium">Verdict</th>
                  <th className="pb-2 text-right font-medium sr-only">Remove</th>
                </tr>
              </thead>
              <tbody>
                {positions.map((p) => {
                  const live = quotes[p.symbol]?.ltp ?? p.ltp
                  return (
                    <tr key={p.position_id} className="border-b border-edge/50 last:border-0">
                      <td className="py-2.5">
                        <SymbolLink symbol={p.symbol} />
                        <div className="text-[10px] text-slate-600">{p.days_held}d held</div>
                      </td>
                      <td className="tabular py-2.5 text-right text-slate-300">{p.qty}</td>
                      <td className="tabular py-2.5 text-right text-slate-400">
                        <Money value={p.avg_price} />
                      </td>
                      <td className="tabular py-2.5 text-right text-white">
                        <Money value={live} />
                      </td>
                      <td className="py-2.5 text-right">
                        <Pct value={p.pnl_pct} />
                        <div className="text-[10px] text-slate-600">
                          ₹{p.pnl_abs.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                        </div>
                      </td>
                      <td className="tabular py-2.5 text-right text-slate-400">
                        ₹{p.net_pnl_after_costs.toLocaleString('en-IN', { maximumFractionDigits: 0 })}
                      </td>
                      <td className="py-2.5">
                        <div className="tabular mb-1 text-xs text-slate-300">
                          {p.health_score.toFixed(0)}
                        </div>
                        <div className="w-20">
                          <Meter value={p.health_score} />
                        </div>
                      </td>
                      <td className="py-2.5">
                        <VerdictChip verdict={p.verdict} />
                        <div className="mt-1 max-w-[220px] text-[10px] leading-snug text-slate-500">
                          {p.reason}
                        </div>
                        {p.persistence?.note && (
                          <div
                            className={`mt-1 max-w-[220px] text-[10px] leading-snug ${
                              p.persistence.adjustment === 'escalated'
                                ? 'text-bear'
                                : 'text-amber-500/80'
                            }`}
                          >
                            {p.persistence.note}
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 text-right">
                        <button
                          className="rounded border border-edge px-2 py-1 text-[11px] text-slate-500 hover:border-bear hover:text-bear disabled:opacity-40"
                          disabled={removing === p.position_id}
                          onClick={() => remove(p.position_id, p.symbol)}
                          title={`Remove ${p.symbol} from the book`}
                        >
                          {removing === p.position_id ? '...' : 'Remove'}
                        </button>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}

        {unpriced.length > 0 && (
          <div className="mt-4 rounded border border-amber-900/40 bg-amber-950/20 p-3">
            <div className="mb-2 text-[11px] uppercase tracking-wide text-amber-500/90">
              Not priced ({unpriced.length})
            </div>
            <p className="mb-3 text-[11px] leading-snug text-slate-400">
              These holdings have no price history, so they carry no health score
              and are excluded from the risk figures above.
            </p>
            {unpriced.map((u) => (
              <div
                key={u.position_id}
                className="flex items-center justify-between border-t border-edge/40 py-2 first:border-0"
              >
                <div>
                  <div className="text-sm text-slate-200">{u.symbol}</div>
                  <div className="text-[10px] text-slate-500">
                    {u.qty} @ <Money value={u.avg_price} /> - {u.reason}
                  </div>
                </div>
                <button
                  className="rounded border border-edge px-2 py-1 text-[11px] text-slate-400 hover:text-bear"
                  onClick={() => remove(u.position_id, u.symbol)}
                >
                  Remove
                </button>
              </div>
            ))}
          </div>
        )}
      </Card>

      <Card title="Add a holding">
        <div className="flex flex-wrap items-end gap-3">
          {[
            { k: 'symbol', label: 'Symbol', ph: 'RELIANCE' },
            { k: 'qty', label: 'Qty', ph: '50' },
            {
              k: 'avg_price',
              label: priceLoading ? 'Avg price (fetching…)' : priceIsAuto ? 'Avg price (live)' : 'Avg price',
              ph: '2400',
            },
            { k: 'stop_loss', label: 'Stop (optional)', ph: '2250' },
          ].map((f) => (
            <div key={f.k}>
              <label className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600">
                {f.label}
              </label>
              <input
                value={(form as any)[f.k]}
                onChange={(e) => {
                  if (f.k === 'avg_price') setPriceIsAuto(false)
                  setForm({ ...form, [f.k]: e.target.value })
                }}
                placeholder={f.ph}
                className="w-32 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200 placeholder:text-slate-600"
              />
            </div>
          ))}
          <Button onClick={add} busy={busy}>
            Add position
          </Button>
        </div>
        {addError && (
          <p className="mt-3 text-xs text-bear">{addError}</p>
        )}
      </Card>
    </div>
  )
}
