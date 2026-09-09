import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Button, Card, Empty } from '../components/ui'

/**
 * The slow lane.
 *
 * A research dossier takes 30–120 seconds because it actually reads sources,
 * so this is deliberately a separate page rather than a spinner inside the
 * stock view. Every claim carries a citation; a dossier that cannot cite is a
 * dossier that should not be read.
 */
export default function Research() {
  const [symbol, setSymbol] = useState('')
  const [universe, setUniverse] = useState<{ symbol: string; name: string }[]>([])
  const [dossier, setDossier] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.universe(500).then(setUniverse).catch(() => {})
  }, [])

  async function load(target: string) {
    setError(null)
    setDossier(null)
    try {
      setDossier(await api.research(target))
    } catch {
      setDossier(null)
    }
  }

  async function run() {
    if (!symbol) return
    setBusy(true)
    setError(null)
    try {
      setDossier(await api.runResearch(symbol))
    } catch (err: any) {
      setError(err?.message ?? 'Research could not be run.')
    } finally {
      setBusy(false)
    }
  }

  const facts: any[] = dossier?.facts ?? []
  const sources: any[] = dossier?.sources ?? []

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">Research</h1>
          <p className="text-xs text-slate-500">
            Deep dossiers. Slow by design — 30 to 120 seconds, because it reads sources.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            list="research-universe"
            value={symbol}
            onChange={(e) => {
              const next = e.target.value.toUpperCase()
              setSymbol(next)
              if (universe.some((u) => u.symbol === next)) load(next)
            }}
            placeholder="Symbol"
            className="w-40 rounded border border-edge bg-ink-700 px-2 py-1.5 text-xs uppercase text-slate-200 outline-none focus:border-accent"
          />
          <datalist id="research-universe">
            {universe.map((u) => (
              <option key={u.symbol} value={u.symbol}>
                {u.name}
              </option>
            ))}
          </datalist>
          <Button onClick={run} busy={busy}>
            Run research
          </Button>
        </div>
      </div>

      {error && (
        <div className="rounded border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bear">
          {error}
        </div>
      )}

      {busy && (
        <Card>
          <p className="text-xs text-slate-400">
            Reading sources for {symbol}. This takes up to two minutes — the slow lane does
            not share the cycle's latency budget, which is the point of it being separate.
          </p>
        </Card>
      )}

      {!dossier && !busy ? (
        <Card>
          <Empty message="Pick a symbol to see its dossier, or run fresh research." />
        </Card>
      ) : dossier ? (
        <div className="space-y-4">
          <Card
            title={`${dossier.symbol ?? symbol} dossier`}
            right={
              <span className="text-[11px] text-slate-500">
                {dossier.version ? `v${dossier.version}` : ''}
                {dossier.as_of ? ` · ${new Date(dossier.as_of).toLocaleDateString()}` : ''}
              </span>
            }
          >
            {dossier.summary ? (
              <p className="text-xs leading-relaxed text-slate-300">{dossier.summary}</p>
            ) : (
              <p className="text-xs text-slate-500">No summary in this dossier.</p>
            )}

            {typeof dossier.quality_score === 'number' && (
              <div className="mt-3 flex items-center gap-3 border-t border-edge pt-3">
                <span className="text-[10px] uppercase text-slate-600">Quality</span>
                <span className="tabular text-sm text-slate-200">
                  {dossier.quality_score.toFixed(0)}/100
                </span>
                <span className="text-[11px] text-slate-600">
                  coverage, citation density, source tier and recency
                </span>
              </div>
            )}
          </Card>

          {facts.length > 0 && (
            <Card title={`${facts.length} facts`} subtitle="Every claim, with its source">
              <ul className="space-y-2">
                {facts.map((f: any, i: number) => (
                  <li key={f.id ?? i} className="border-b border-edge/40 pb-2 last:border-0">
                    <div className="text-xs text-slate-300">{f.statement ?? f.text}</div>
                    <div className="mt-0.5 text-[11px] text-slate-600">
                      {f.id && <span className="mr-2 text-slate-500">{f.id}</span>}
                      {f.source ?? f.src ?? 'no source recorded'}
                      {f.as_of ? ` · ${f.as_of}` : ''}
                    </div>
                  </li>
                ))}
              </ul>
            </Card>
          )}

          {sources.length > 0 && (
            <Card title="Sources">
              <ul className="space-y-1 text-[11px]">
                {sources.map((s: any, i: number) => (
                  <li key={i} className="text-slate-500">
                    {s.url ? (
                      <a
                        href={s.url}
                        target="_blank"
                        rel="noopener noreferrer nofollow"
                        className="text-accent hover:underline"
                      >
                        {s.title ?? s.url}
                      </a>
                    ) : (
                      (s.title ?? JSON.stringify(s))
                    )}
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      ) : null}
    </div>
  )
}
