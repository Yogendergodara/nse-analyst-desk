import { useEffect, useMemo, useState } from 'react'
import { api, type CycleResult, type ThemedResult } from '../lib/api'
import { useStream } from '../lib/ws'
import {
  ActionChip,
  AgentBars,
  Button,
  Card,
  Empty,
  Meter,
  Pct,
  SymbolLink,
} from '../components/ui'
import { ThemeSearch, ThemeMatches } from '../components/ThemeSearch'

/**
 * The Top 10.
 *
 * Three things the previous version could not show, all of which the backend
 * had been returning and the page discarded:
 *
 * **Why the list is short.** The publication gate withholds candidates, so a
 * cycle regularly publishes four rather than ten. Without the withheld list the
 * page looks thin for no stated reason, which reads as a bug rather than as a
 * decision.
 *
 * **How the book is sized.** HRP and volatility targeting decide each position
 * as a share of capital, and the scaling frequently cuts gross exposure well
 * below 100%. A quantity with no weight beside it hides that entirely.
 *
 * **What each verdict means.** "ACCUMULATE" is not self-explanatory, and the
 * gate returns its own definition.
 */
export default function Picks() {
  const [cycle, setCycle] = useState<CycleResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [sector, setSector] = useState<string>('all')
  const [showWithheld, setShowWithheld] = useState(false)
  // A themed answer replaces the view without touching the published Top 10 —
  // it is a query result, not the desk's own view.
  const [themed, setThemed] = useState<ThemedResult | null>(null)

  // A themed run shows its own cycle; clearing it returns to the published one.
  const shown = themed?.cycle ?? cycle
  const symbols = useMemo(() => (shown?.picks || []).map((p) => p.symbol), [shown])
  const { quotes, connected } = useStream(symbols)

  useEffect(() => {
    api.picks().then(setCycle).catch(() => {})
  }, [])

  const run = async () => {
    setBusy(true)
    setError(null)
    try {
      setCycle(await api.runCycle())
    } catch (err: any) {
      setError(err?.message ?? 'The cycle could not be run.')
    } finally {
      setBusy(false)
    }
  }

  const sectors = useMemo(
    () => ['all', ...new Set((shown?.picks || []).map((p) => p.sector))],
    [shown],
  )

  // A sector held over from the previous result set filters the new one to
  // nothing — and silently, because a <select> whose value has no matching
  // <option> displays the first one instead. The page then showed "2 published"
  // above an empty state.
  useEffect(() => {
    if (sector !== 'all' && !sectors.includes(sector)) setSector('all')
  }, [sectors, sector])
  const picks = (shown?.picks || []).filter((p) => sector === 'all' || p.sector === sector)
  const withheld = shown?.withheld ?? []
  const allocation = shown?.allocation
  const scaling = allocation?.scaling ?? null

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">
            {themed
              ? `${shown?.picks.length ?? 0} for "${themed.query}"`
              : shown
                ? `${shown.picks.length} published`
                : 'Top 10'}
          </h1>
          <p className="text-xs text-slate-500">
            {shown
              ? themed
                ? `Fresh ${shown.universe_size}-stock universe for this query, screened to ${shown.screened}, ranked to ${shown.ranked}, ${shown.picks.length} published — not the desk's ${cycle?.universe_size ?? shown.universe_size}-stock universe`
                : `${shown.universe_size} screened to ${shown.screened}, ranked to ${shown.ranked}, ${shown.picks.length} published · regime ${shown.regime ?? 'not measured'}`
              : 'no cycle yet'}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={`text-[10px] ${connected ? 'text-bull' : 'text-slate-600'}`}
            title={connected ? 'Live prices streaming' : 'Live stream not connected'}
          >
            ● live
          </span>
          <select
            value={sector}
            onChange={(e) => setSector(e.target.value)}
            className="rounded border border-edge bg-ink-700 px-2 py-1.5 text-xs text-slate-300"
          >
            {sectors.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <Button onClick={run} busy={busy}>
            Re-run
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bear">
          {error}
        </div>
      )}

      <ThemeSearch onResult={setThemed} />

      {themed && (
        <div className="flex flex-wrap items-center gap-3 rounded-md border-2 border-accent/50 bg-accent/10 px-3 py-2.5 text-xs">
          <span className="font-semibold text-accent">
            ⚠ New, smaller universe — {themed.resolution.count} stock
            {themed.resolution.count === 1 ? '' : 's'} matched your query, ranked on
            their own. This is not a filter of the desk's{' '}
            {cycle?.universe_size ? `${cycle.universe_size}-stock` : ''} Top 10.
          </span>
          <span className="text-slate-500">{themed.resolution.intent.summary}</span>
          <button
            onClick={() => setThemed(null)}
            className="ml-auto shrink-0 rounded border border-edge px-2 py-1 text-slate-300 transition hover:border-accent/50 hover:text-accent"
          >
            ← back to the desk's Top 10
          </button>
        </div>
      )}

      {themed && !themed.ranked && <ThemeMatches result={themed} />}

      {shown?.kill_switch?.engaged && (
        <Card>
          <div className="text-xs text-bear">
            <strong>Publication is halted.</strong> {shown.kill_switch.reason}
            <div className="mt-1 text-slate-500">
              Every candidate below the halt was withheld. Nothing here is a new
              recommendation.
            </div>
          </div>
        </Card>
      )}

      {shown?.degraded && (
        <Card>
          <div className="text-xs text-warn">
            <strong>Degraded run.</strong> {shown.degraded_reason}
          </div>
        </Card>
      )}

      {/* ------------------------------------------------------ the book */}
      {allocation?.method && (
        <Card title="The book" subtitle="How these positions were sized together">
          <div className="grid gap-4 sm:grid-cols-4">
            <div>
              <div className="text-[10px] uppercase text-slate-600">Method</div>
              <div className="text-sm text-slate-200">
                {allocation.method === 'hrp' ? 'Hierarchical risk parity' : allocation.method}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase text-slate-600">Gross exposure</div>
              <div className="tabular text-sm text-slate-200">
                {scaling ? `${(scaling.gross_exposure * 100).toFixed(0)}%` : '—'}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase text-slate-600">Portfolio volatility</div>
              <div className="tabular text-sm text-slate-200">
                {scaling ? `${(scaling.realised_vol * 100).toFixed(1)}%` : '—'}
                {scaling && (
                  <span className="text-slate-600">
                    {' '}
                    / {(scaling.target_vol * 100).toFixed(0)}% target
                  </span>
                )}
              </div>
            </div>
            <div>
              <div className="text-[10px] uppercase text-slate-600">
                Effective positions
              </div>
              <div
                className="tabular text-sm text-slate-200"
                title="1 / sum of squared weights — how many independent bets the book really holds"
              >
                {allocation.diagnostics?.effective_positions ?? '—'}
                <span className="text-slate-600">
                  {' '}
                  of {shown?.picks.length ?? 0}
                </span>
              </div>
            </div>
          </div>
          {scaling && (
            <p className="mt-3 border-t border-edge pt-2 text-[11px] text-slate-500">
              {scaling.reason}
            </p>
          )}
        </Card>
      )}

      {/* ------------------------------------------------------ the picks */}
      {/* A themed run that was too small to rank has already explained itself
          above; repeating "nothing published" underneath would contradict it. */}
      {!picks.length && themed && !themed.ranked ? null : !picks.length ? (
        <Card>
          <Empty
            message={
              themed
                ? `Nothing cleared the publication gate for "${themed.query}".`
                : withheld.length
                  ? 'Nothing cleared the publication gate this cycle.'
                  : 'Nothing published yet.'
            }
            action={
              <Button onClick={run} busy={busy}>
                Run a cycle
              </Button>
            }
          />
        </Card>
      ) : (
        <div className="grid gap-4 xl:grid-cols-2">
          {picks.map((p) => {
            const q = quotes[p.symbol]
            const ltp = q?.ltp ?? p.entry_high
            const toStop = ((ltp - p.stop_loss) / ltp) * 100
            const toTarget = ((p.target1 - ltp) / ltp) * 100
            return (
              <Card key={p.symbol}>
                <div className="mb-3 flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-slate-600">#{p.rank}</span>
                      <SymbolLink symbol={p.symbol} />
                      <ActionChip action={p.action} />
                      {p.generated_by === 'algo' && (
                        <span
                          className="rounded border border-edge px-1.5 text-[10px] text-slate-500"
                          title="Thesis written deterministically — LLM layer not active"
                        >
                          algo
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500">
                      {p.name} · {p.sector}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="tabular text-lg font-semibold text-white">
                      {ltp.toFixed(2)}
                    </div>
                    {q && (
                      <div className="text-[11px]">
                        <Pct value={q.change_pct} />
                      </div>
                    )}
                  </div>
                </div>

                {/* What this verdict actually instructs. */}
                {p.action_definition?.meaning && (
                  <p className="mb-3 rounded border border-edge bg-ink-900 px-2.5 py-1.5 text-[11px] text-slate-400">
                    <span className="text-slate-500">{p.action}: </span>
                    {p.action_definition.meaning}
                    {p.action_definition.implies && (
                      <span className="text-slate-500"> {p.action_definition.implies}.</span>
                    )}
                  </p>
                )}

                <div className="mb-3 grid grid-cols-4 gap-3 text-xs">
                  <div>
                    <div className="text-[10px] uppercase text-slate-600">Entry</div>
                    <div className="tabular text-slate-200">
                      {p.entry_low.toFixed(2)}–{p.entry_high.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-slate-600">Stop</div>
                    <div className="tabular text-bear">{p.stop_loss.toFixed(2)}</div>
                    <div className="text-[10px] text-slate-600">{toStop.toFixed(1)}% away</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-slate-600">Target</div>
                    <div className="tabular text-bull">{p.target1.toFixed(2)}</div>
                    <div className="text-[10px] text-slate-600">
                      {toTarget.toFixed(1)}% away
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase text-slate-600">Size</div>
                    <div className="tabular text-slate-200">{p.suggested_qty}</div>
                    <div className="text-[10px] text-slate-600">
                      {p.portfolio_weight != null
                        ? `${(p.portfolio_weight * 100).toFixed(1)}% of book`
                        : `${p.risk_reward.toFixed(2)}R`}
                    </div>
                  </div>
                </div>

                <div className="mb-3">
                  <div className="mb-1 flex items-center justify-between text-[10px] uppercase text-slate-600">
                    <span>Conviction {p.conviction.toFixed(1)}</span>
                    <span>
                      P(win) {(p.ml_probability * 100).toFixed(0)}% · dispersion{' '}
                      {p.dispersion.toFixed(0)}
                    </span>
                  </div>
                  <Meter value={p.conviction} />
                </div>

                <div className="mb-3">
                  <AgentBars breakdown={p.agent_breakdown} />
                </div>

                {p.patterns.length > 0 && (
                  <div className="mb-3 flex flex-wrap gap-1.5">
                    {p.patterns.map((pat) => (
                      <span
                        key={pat.name}
                        className={`rounded border px-1.5 py-0.5 text-[10px] ${
                          pat.direction === 'bullish'
                            ? 'border-bull/30 text-bull'
                            : 'border-bear/30 text-bear'
                        }`}
                      >
                        {pat.name.replace(/_/g, ' ')}
                      </span>
                    ))}
                  </div>
                )}

                {(p.critic_concerns?.length ?? 0) > 0 && (
                  <div className="mb-3 rounded border border-warn/30 bg-warn/5 px-2.5 py-1.5">
                    <div className="text-[10px] uppercase text-warn">
                      Critic · −{p.critic_penalty.toFixed(0)} conviction
                    </div>
                    <ul className="mt-1 space-y-0.5 text-[11px] text-slate-400">
                      {p.critic_concerns.map((c) => (
                        <li key={c}>· {c}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <p className="text-xs leading-relaxed text-slate-400">{p.thesis}</p>
                <p className="mt-2 border-t border-edge pt-2 text-[11px] text-slate-500">
                  <span className="text-slate-600">Invalidation: </span>
                  {p.invalidation}
                </p>

                {p.market_note && (
                  <p className="mt-2 text-[11px] text-warn">{p.market_note}</p>
                )}
                {p.data_completeness < 1 && (
                  <p className="mt-1 text-[11px] text-slate-600">
                    Built on {(p.data_completeness * 100).toFixed(0)}% of the expected price
                    history.
                  </p>
                )}
              </Card>
            )
          })}
        </div>
      )}

      {/* ------------------------------------------------- what was withheld */}
      {withheld.length > 0 && (
        <Card
          title={`${withheld.length} withheld`}
          subtitle="Candidates that ranked but did not clear the gate"
          action={
            <button
              onClick={() => setShowWithheld((v) => !v)}
              className="text-xs text-slate-400 transition hover:text-slate-200"
            >
              {showWithheld ? 'hide' : 'show'}
            </button>
          }
        >
          {showWithheld ? (
            <div className="-mx-1 overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-[10px] uppercase text-slate-600">
                    <th className="px-1 pb-2">Symbol</th>
                    <th className="px-1 pb-2">Verdict</th>
                    <th className="px-1 pb-2 text-right">Conviction</th>
                    <th className="px-1 pb-2">Blocked by</th>
                    <th className="px-1 pb-2">Reason</th>
                  </tr>
                </thead>
                <tbody>
                  {withheld.map((w) => (
                    <tr key={w.symbol} className="border-t border-edge/60">
                      <td className="px-1 py-1.5">
                        <SymbolLink symbol={w.symbol} />
                      </td>
                      <td className="px-1 py-1.5 text-slate-400">{w.action}</td>
                      <td className="tabular px-1 py-1.5 text-right text-slate-400">
                        {w.conviction.toFixed(1)}
                      </td>
                      <td className="px-1 py-1.5">
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] ${
                            w.blocked_by === 'hard_veto' || w.blocked_by === 'kill_switch'
                              ? 'border-bear/40 text-bear'
                              : 'border-edge text-slate-500'
                          }`}
                        >
                          {w.blocked_by.replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td className="px-1 py-1.5 text-slate-500">{w.reason}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              A short list is a decision, not a fault. Open this to see which candidates were
              held back and by which control.
            </p>
          )}
        </Card>
      )}
    </div>
  )
}
