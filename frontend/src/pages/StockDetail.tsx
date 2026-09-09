import { useEffect, useMemo, useState } from 'react'
import { useParams } from 'react-router-dom'
import { api } from '../lib/api'
import CandleChart from '../components/CandleChart'
import { ActionChip, AgentBars, Button, Card, Empty, Meter } from '../components/ui'
import { RelatedStocks } from '../components/RelatedStocks'
import { useStream } from '../lib/ws'

interface Bar {
  time: number
  open: number
  high: number
  low: number
  close: number
}

// '5m' -> 300, '1h' -> 3600. Falls back to 5 minutes for anything unexpected
// rather than throwing - a malformed interval string should degrade the live
// bar, not the whole page.
function intervalToSeconds(interval: string | undefined): number {
  const match = /^(\d+)([mh])$/.exec(interval ?? '')
  if (!match) return 300
  const n = Number(match[1])
  return match[2] === 'h' ? n * 3600 : n * 60
}

export default function StockDetail() {
  const { symbol = '' } = useParams()
  const [detail, setDetail] = useState<any>(null)
  const [chart, setChart] = useState<any>(null)
  const [error, setError] = useState<string | null>(null)
  const [dossier, setDossier] = useState<any>(null)
  const [researching, setResearching] = useState(false)

  // A daily candle only ever plots once that trading day fully closes, so it
  // structurally cannot show today's session in progress. Intraday is a
  // separate fetch, on demand - most visits want the daily view, and not every
  // adapter offers intraday at all (a 501 here just disables the toggle).
  const [view, setView] = useState<'daily' | 'intraday'>('daily')
  const [intradayChart, setIntradayChart] = useState<any>(null)
  const [intradayError, setIntradayError] = useState<string | null>(null)
  const [intradayLoading, setIntradayLoading] = useState(false)
  // The forming bar, reconstructed from live ticks between full refetches -
  // without this the intraday view was a one-shot fetch that never moved
  // again: real data stopped the moment the page finished loading.
  const [liveBar, setLiveBar] = useState<Bar | null>(null)

  useEffect(() => {
    setDetail(null)
    setChart(null)
    setDossier(null)
    setView('daily')
    setIntradayChart(null)
    setIntradayError(null)
    setLiveBar(null)
    api.research(symbol).then(setDossier).catch(() => setDossier(null))
    Promise.all([api.detail(symbol), api.candles(symbol, 300)])
      .then(([d, c]) => {
        setDetail(d)
        setChart(c)
      })
      .catch((e) => setError(e.message))
  }, [symbol])

  useEffect(() => {
    if (view !== 'intraday' || intradayChart || intradayLoading) return
    setIntradayLoading(true)
    setIntradayError(null)
    api
      .intraday(symbol)
      .then(setIntradayChart)
      .catch((e) => setIntradayError(e?.message ?? 'Intraday bars are not available for this stock.'))
      .finally(() => setIntradayLoading(false))
  }, [view, symbol])

  // Only subscribed while the intraday tab is actually open - no point paying
  // for a tick stream nobody is looking at.
  const streamSymbols = useMemo(
    () => (view === 'intraday' && symbol ? [symbol.toUpperCase()] : []),
    [view, symbol],
  )
  const { quotes } = useStream(streamSymbols)

  useEffect(() => {
    const lastReal: Bar | undefined = intradayChart?.candles?.[intradayChart.candles.length - 1]
    const tick = quotes[symbol.toUpperCase()]
    if (view !== 'intraday' || !lastReal || !tick) return

    const intervalSeconds = intervalToSeconds(intradayChart?.interval)
    const tickEpoch = Math.floor(new Date(tick.ts).getTime() / 1000)
    const bucketStart = Math.floor(tickEpoch / intervalSeconds) * intervalSeconds
    if (bucketStart < lastReal.time) return // a stale tick from before the last fetched bar

    setLiveBar((prev) => {
      // Same bucket as the bar already forming (or, on the first tick after a
      // fetch, the same bucket as the last real bar): extend it. A newer
      // bucket than either: `series.update()` appends this as a new bar
      // rather than overwriting - exactly the "next candle starts" moment.
      const base = prev && prev.time === bucketStart
        ? prev
        : bucketStart === lastReal.time
          ? lastReal
          : null
      if (base) {
        return {
          time: bucketStart,
          open: base.open,
          high: Math.max(base.high, tick.ltp),
          low: Math.min(base.low, tick.ltp),
          close: tick.ltp,
        }
      }
      return { time: bucketStart, open: tick.ltp, high: tick.ltp, low: tick.ltp, close: tick.ltp }
    })
  }, [quotes, view, symbol, intradayChart])

  if (error) return <Card><Empty message={error} /></Card>
  if (!detail || !chart) return <Card><Empty message="loading…" /></Card>

  const shown = view === 'intraday' ? intradayChart : chart

  const ind = detail.indicators
  const rec = detail.recommendation
  const markers = rec
    ? [
        { price: rec.entry_high, label: 'entry', colour: '#60a5fa' },
        { price: rec.stop_loss, label: 'stop', colour: '#ef4444' },
        { price: rec.target1, label: 'T1', colour: '#22c55e' },
      ]
    : []

  const levelMarkers = [
    ...(detail.levels?.resistance || []).slice(0, 2).map((l: any) => ({
      price: l.level,
      label: `R ${l.touches}`,
      colour: '#64748b',
    })),
    ...(detail.levels?.support || []).slice(0, 2).map((l: any) => ({
      price: l.level,
      label: `S ${l.touches}`,
      colour: '#475569',
    })),
  ]

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">
            {detail.symbol}
            <span className="ml-2 text-sm font-normal text-slate-500">{detail.name}</span>
          </h1>
          <p className="text-xs text-slate-500">
            {detail.sector} · impact cost {detail.status.impact_cost}%
            {detail.status.asm_stage && (
              <span className="ml-2 text-bear">under ASM {detail.status.asm_stage}</span>
            )}
            {detail.status.fno_ban && <span className="ml-2 text-bear">F&O ban</span>}
          </p>
        </div>
        <div className="text-right">
          <div className="tabular text-2xl font-semibold text-white">{detail.ltp.toFixed(2)}</div>
          {rec && <ActionChip action={rec.action} />}
        </div>
      </div>

      <Card
        title="Price, levels and plan"
        action={
          <div className="flex gap-1 text-[11px]">
            {(['daily', 'intraday'] as const).map((v) => (
              <button
                key={v}
                onClick={() => setView(v)}
                className={`rounded border px-2 py-0.5 transition ${
                  view === v
                    ? 'border-accent/40 bg-accent/10 text-accent'
                    : 'border-edge text-slate-500 hover:text-slate-300'
                }`}
              >
                {v === 'daily' ? 'Daily' : 'Intraday (5m)'}
              </button>
            ))}
          </div>
        }
      >
        {view === 'intraday' && intradayLoading && (
          <div className="flex h-[440px] items-center justify-center text-sm text-slate-600">
            loading intraday bars…
          </div>
        )}
        {view === 'intraday' && intradayError && (
          <div className="flex h-[440px] items-center justify-center text-sm text-slate-600">
            {intradayError}
          </div>
        )}
        {(view === 'daily' || (view === 'intraday' && shown && !intradayLoading && !intradayError)) && (
          <CandleChart
            candles={shown.candles}
            overlays={shown.overlays}
            markers={[...markers, ...levelMarkers]}
            height={440}
            timeVisible={view === 'intraday'}
            liveBar={view === 'intraday' ? liveBar : null}
          />
        )}
      </Card>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Indicators">
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            {[
              ['RSI 14', ind.rsi14.toFixed(1)],
              ['ADX 14', ind.adx14.toFixed(1)],
              ['MACD hist', ind.macd_hist.toFixed(2)],
              ['vs 200-EMA', `${((ind.close / ind.ema200 - 1) * 100).toFixed(1)}%`],
              ['vs 50-EMA', `${((ind.close / ind.ema50 - 1) * 100).toFixed(1)}%`],
              ['Volume', `${ind.volume_ratio_20d.toFixed(2)}x`],
              ['Rel strength', `${ind.rel_strength.toFixed(1)}%`],
              ['From 52w high', `${ind.dist_from_52w_high.toFixed(1)}%`],
              ['ATR', `${((ind.atr14 / ind.close) * 100).toFixed(2)}%`],
              ['Realised vol', `${ind.realised_vol.toFixed(1)}%`],
            ].map(([k, v]) => (
              <div key={k as string} className="flex justify-between border-b border-edge/40 pb-1">
                <dt className="text-slate-500">{k}</dt>
                <dd className="tabular text-slate-200">{v}</dd>
              </div>
            ))}
          </dl>
        </Card>

        <Card title="Fundamentals">
          <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
            {Object.entries(detail.fundamentals).map(([k, v]) => (
              <div key={k} className="flex justify-between border-b border-edge/40 pb-1">
                <dt className="capitalize text-slate-500">{k.replace(/_/g, ' ')}</dt>
                <dd className="tabular text-slate-200">{String(v)}</dd>
              </div>
            ))}
          </dl>
        </Card>

        <Card title={rec ? 'Analyst scorecards' : 'Not in the current Top 10'}>
          {rec ? (
            <>
              <div className="mb-3">
                <div className="mb-1 flex justify-between text-[10px] uppercase text-slate-600">
                  <span>Conviction {rec.conviction.toFixed(0)}</span>
                  <span>dispersion {rec.dispersion.toFixed(0)}</span>
                </div>
                <Meter value={rec.conviction} />
              </div>
              <AgentBars breakdown={rec.agent_breakdown} />
              <p className="mt-3 border-t border-edge pt-3 text-xs leading-relaxed text-slate-400">
                {rec.thesis}
              </p>
              <p className="mt-2 text-[11px] text-slate-500">
                <span className="text-slate-600">Invalidation: </span>
                {rec.invalidation}
              </p>
            </>
          ) : (
            <Empty message="This symbol did not make the latest published list." />
          )}
        </Card>
      </div>

      <Card
        title="Research dossier"
        right={
          <Button
            onClick={async () => {
              setResearching(true)
              try { setDossier(await api.runResearch(symbol)) } finally { setResearching(false) }
            }}
            busy={researching}
            variant="ghost"
          >
            {dossier ? 'Refresh research' : 'Research this stock'}
          </Button>
        }
      >
        {!dossier ? (
          <Empty message="No dossier yet. Deep research runs in the slow lane — it never blocks the analysis cycle." />
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3 text-[11px]">
              <span className="rounded border border-edge px-2 py-0.5 text-slate-400">
                v{dossier.version}
              </span>
              <span className="text-slate-500">
                quality {dossier.quality_score}/100 · {dossier.generated_by}
              </span>
              {dossier.stripped_claims?.length > 0 && (
                <span className="text-warn">
                  {dossier.stripped_claims.length} uncited claim(s) stripped before storage
                </span>
              )}
            </div>

            <p className="text-xs leading-relaxed text-slate-400">{dossier.thesis}</p>

            <div className="grid gap-4 sm:grid-cols-2">
              {[
                ['Bull case', dossier.bull_case, 'text-bull'],
                ['Bear case', dossier.bear_case, 'text-bear'],
              ].map(([label, items, colour]: any) => (
                <div key={label}>
                  <h3 className={`mb-1.5 text-[10px] uppercase tracking-wider ${colour}`}>
                    {label}
                  </h3>
                  {items?.length ? (
                    <ul className="space-y-1 text-xs text-slate-400">
                      {items.map((c: string, i: number) => <li key={i}>· {c}</li>)}
                    </ul>
                  ) : (
                    <p className="text-[11px] text-slate-600">nothing supported by the sources</p>
                  )}
                </div>
              ))}
            </div>

            {dossier.red_flags?.length > 0 && (
              <div>
                <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-warn">
                  Red flags
                </h3>
                <ul className="space-y-1 text-xs text-warn">
                  {dossier.red_flags.map((c: string, i: number) => <li key={i}>· {c}</li>)}
                </ul>
              </div>
            )}

            {dossier.citations?.length > 0 && (
              <div>
                <h3 className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-500">
                  Citations — every claim traces to a source
                </h3>
                <ul className="space-y-1 text-[11px]">
                  {dossier.citations.map((c: any, i: number) => (
                    <li key={i} className="flex items-center gap-2">
                      <span className={`rounded px-1 text-[9px] ${
                        c.tier === 1 ? 'bg-bull/20 text-bull'
                        : c.tier === 2 ? 'bg-accent/20 text-accent'
                        : 'bg-slate-500/20 text-slate-400'}`}>
                        T{c.tier}
                      </span>
                      <span className="text-slate-600">{c.claim_path}</span>
                      <a href={c.source_url} target="_blank" rel="noreferrer"
                         className="text-slate-400 hover:text-accent">
                        {c.source_name}
                      </a>
                      <span className="text-slate-700">{c.published_at?.slice(0, 10)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Detected patterns">
          {!detail.patterns.length ? (
            <p className="text-xs text-slate-600">No pattern detected on the daily timeframe.</p>
          ) : (
            <ul className="space-y-2">
              {detail.patterns.map((p: any) => (
                <li key={p.name} className="flex items-center justify-between text-xs">
                  <span
                    className={p.direction === 'bullish' ? 'text-bull' : 'text-bear'}
                  >
                    {p.name.replace(/_/g, ' ')}
                  </span>
                  <span className="tabular text-slate-500">
                    confidence {(p.confidence * 100).toFixed(0)}%
                    {p.level && ` · level ${p.level.toFixed(2)}`}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </Card>

        <Card title="News and events">
          {!detail.news.length ? (
            <p className="text-xs text-slate-600">No material items in the window.</p>
          ) : (
            <ul className="space-y-2">
              {detail.news.map((n: any, i: number) => (
                <li key={i} className="border-b border-edge/40 pb-2 text-xs last:border-0">
                  <div className="text-slate-300">{n.headline}</div>
                  <div className="mt-0.5 text-[10px] text-slate-600">
                    materiality {typeof n.materiality === 'number' ? `${n.materiality}/5` : 'unmeasured'} · sentiment{' '}
                    {typeof n.sentiment === 'number' ? (
                      <span className={n.sentiment > 0 ? 'text-bull' : 'text-bear'}>
                        {n.sentiment > 0 ? '+' : ''}
                        {n.sentiment.toFixed(2)}
                      </span>
                    ) : (
                      <span>unmeasured</span>
                    )}{' '}
                    · {n.source}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>

        {/* Where to go next. The Top 10 is what the desk chose; this is how you
            move sideways from a stock you were already looking at. */}
        <RelatedStocks symbol={symbol} />
      </div>
    </div>
  )
}
