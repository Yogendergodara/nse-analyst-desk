import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Button, Card, Empty, Meter, Stat } from '../components/ui'
import { FactorICPanel } from '../components/FactorIC'

export default function Accuracy() {
  const [data, setData] = useState<any>(null)
  const [backtest, setBacktest] = useState<any>(null)
  const [busy, setBusy] = useState<string | null>(null)

  const load = () => api.accuracy().then(setData).catch(() => {})
  useEffect(() => { load() }, [])

  const runScoring = async () => {
    setBusy('scoring')
    try {
      await api.runScoring()
      await load()
    } finally { setBusy(null) }
  }

  const runBacktest = async () => {
    setBusy('backtest')
    try { setBacktest(await api.backtest()) } finally { setBusy(null) }
  }

  const s = data?.summary
  const hasOutcomes = s && s.n > 0

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">Accuracy</h1>
          <p className="text-xs text-slate-500">
            Every published pick is walked forward bar by bar, net of Indian transaction costs
            and measured against the index.
          </p>
        </div>
        <div className="flex gap-2">
          <Button onClick={runScoring} busy={busy === 'scoring'} variant="ghost">
            Score outcomes
          </Button>
          <Button onClick={runBacktest} busy={busy === 'backtest'}>Run backtest</Button>
        </div>
      </div>

      {!hasOutcomes ? (
        <Card>
          <Empty
            message="No outcomes scored yet. Picks become measurable once their horizon has passed — until then the system reports nothing rather than guessing."
            action={<Button onClick={runScoring} busy={busy === 'scoring'}>Score what is due</Button>}
          />
        </Card>
      ) : (
        <>
          <div className="grid gap-4 md:grid-cols-5">
            <Card><Stat label="Sample" value={String(s.n)} sub="scored outcomes" /></Card>
            <Card>
              <Stat label="Win rate" value={`${s.win_rate}%`}
                tone={s.win_rate >= 50 ? 'bull' : 'warn'} />
            </Card>
            <Card>
              <Stat label="Avg return" value={`${s.avg_return_after_costs}%`}
                sub="after costs" tone={s.avg_return_after_costs >= 0 ? 'bull' : 'bear'} />
            </Card>
            <Card>
              <Stat label="Alpha" value={`${s.avg_alpha}%`} sub="vs index"
                tone={s.avg_alpha >= 0 ? 'bull' : 'bear'} />
            </Card>
            <Card>
              <Stat label="Max drawdown" value={`${s.max_drawdown_pct}%`} tone="bear" />
            </Card>
          </div>

          <Card title="Outcome breakdown">
            <div className="grid gap-6 sm:grid-cols-3">
              {[
                ['Hit target first', s.hit_target_pct, 'bg-bull'],
                ['Hit stop first', s.hit_stop_pct, 'bg-bear'],
                ['Neither', Math.max(0, 100 - s.hit_target_pct - s.hit_stop_pct), 'bg-slate-500'],
              ].map(([label, pct, colour]) => (
                <div key={label as string}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-slate-400">{label}</span>
                    <span className="tabular text-slate-300">{pct as number}%</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-ink-600">
                    <div className={`h-full ${colour}`} style={{ width: `${pct}%` }} />
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-4 text-[11px] text-slate-600">
              A bar that spans both the stop and the target is scored as a stop — without
              intraday data the order is unknown, and assuming the favourable one is how
              backtests flatter themselves.
            </p>
          </Card>
        </>
      )}

      {data?.weights && Object.keys(data.weights).length > 0 && (
        <Card title="Learned analyst weights">
          <p className="mb-3 text-[11px] text-slate-600">
            Derived from measured accuracy and shrunk toward the prior, so a small sample
            cannot swing the fusion.
          </p>
          <table className="w-full text-sm">
            <thead className="text-[10px] uppercase tracking-wider text-slate-500">
              <tr className="border-b border-edge">
                <th className="pb-2 text-left font-medium">Agent</th>
                <th className="pb-2 text-left font-medium">Regime</th>
                <th className="pb-2 text-right font-medium">n</th>
                <th className="pb-2 text-right font-medium">Hit rate</th>
                <th className="pb-2 text-right font-medium">Brier</th>
                <th className="pb-2 text-left font-medium">Weight</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries<any>(data.weights).map(([agent, w]) => (
                <tr key={agent} className="border-b border-edge/50 last:border-0">
                  <td className="py-2 capitalize text-slate-200">{agent}</td>
                  <td className="py-2 text-slate-500">{w.regime}</td>
                  <td className="tabular py-2 text-right text-slate-400">{w.n}</td>
                  <td className="tabular py-2 text-right text-slate-300">
                    {Number(w.hit_rate).toFixed(3)}
                  </td>
                  <td className="tabular py-2 text-right text-slate-400">
                    {Number(w.brier).toFixed(3)}
                  </td>
                  <td className="py-2">
                    <div className="flex items-center gap-2">
                      <div className="w-24"><Meter value={Number(w.weight) * 50} /></div>
                      <span className="tabular text-xs text-slate-300">
                        {Number(w.weight).toFixed(2)}
                      </span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}

      {backtest && (
        <Card title={`Backtest ${backtest.from} → ${backtest.to}`}>
          <div className="mb-4 grid gap-4 sm:grid-cols-4">
            <Stat label="Trades" value={String(backtest.summary.trades)} />
            <Stat label="Win rate" value={`${backtest.summary.win_rate}%`}
              tone={backtest.summary.win_rate >= 50 ? 'bull' : 'warn'} />
            <Stat label="Alpha" value={`${backtest.summary.avg_alpha}%`}
              tone={backtest.summary.avg_alpha >= 0 ? 'bull' : 'bear'} />
            <Stat label="Max drawdown" value={`${backtest.summary.max_drawdown_pct}%`}
              tone="bear" />
          </div>
          <div className="max-h-72 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-ink-800 text-[10px] uppercase text-slate-500">
                <tr className="border-b border-edge">
                  <th className="pb-2 text-left font-medium">Date</th>
                  <th className="pb-2 text-left font-medium">Symbol</th>
                  <th className="pb-2 text-right font-medium">Entry</th>
                  <th className="pb-2 text-right font-medium">Return</th>
                  <th className="pb-2 text-right font-medium">Bench</th>
                  <th className="pb-2 text-left font-medium">Exit</th>
                </tr>
              </thead>
              <tbody>
                {backtest.trades.map((t: any, i: number) => (
                  <tr key={i} className="border-b border-edge/40 last:border-0">
                    <td className="py-1.5 text-slate-500">{t.date}</td>
                    <td className="py-1.5 text-slate-200">{t.symbol}</td>
                    <td className="tabular py-1.5 text-right text-slate-400">
                      {t.entry.toFixed(2)}
                    </td>
                    <td className={`tabular py-1.5 text-right ${
                      t.return_pct >= 0 ? 'text-bull' : 'text-bear'}`}>
                      {t.return_pct >= 0 ? '+' : ''}{t.return_pct.toFixed(2)}%
                    </td>
                    <td className="tabular py-1.5 text-right text-slate-600">
                      {t.benchmark_pct.toFixed(2)}%
                    </td>
                    <td className="py-1.5 text-slate-500">
                      {t.hit_target ? 'target' : t.hit_stop ? 'stop' : `${t.bars_held}d close`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {/* Whether the factors were predictive at all — a separate question from
          whether the trades made money, and the more fundamental one. */}
      {backtest?.factor_ic && <FactorICPanel report={backtest.factor_ic} />}

      <p className="text-[11px] text-slate-600">
        {data?.note ?? 'Past performance does not indicate future results.'}
      </p>
    </div>
  )
}
