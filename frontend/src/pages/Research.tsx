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

  // The backend's Dossier (agents/research.py) has no `summary`, `facts` or
  // `sources` fields - it returns `thesis`, `bull_case`/`bear_case`/
  // `red_flags`, and `citations`. Reading the old field names left every
  // dossier looking empty ("No summary in this dossier") no matter how much
  // real, cited content came back.
  const bullCase: string[] = dossier?.bull_case ?? []
  const bearCase: string[] = dossier?.bear_case ?? []
  const redFlags: string[] = dossier?.red_flags ?? []
  const citations: any[] = dossier?.citations ?? []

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
            {dossier.thesis ? (
              <p className="text-xs leading-relaxed text-slate-300">{dossier.thesis}</p>
            ) : (
              <p className="text-xs text-slate-500">No thesis in this dossier.</p>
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

          {(dossier.business_model || dossier.industry_outlook || dossier.management_guidance) && (
            <Card title="Business & outlook">
              <dl className="space-y-2 text-xs text-slate-300">
                {dossier.business_model && (
                  <div>
                    <dt className="text-[10px] uppercase text-slate-600">Business model</dt>
                    <dd>{dossier.business_model}</dd>
                  </div>
                )}
                {dossier.industry_outlook && (
                  <div>
                    <dt className="text-[10px] uppercase text-slate-600">Industry outlook</dt>
                    <dd>{dossier.industry_outlook}</dd>
                  </div>
                )}
                {dossier.management_guidance && (
                  <div>
                    <dt className="text-[10px] uppercase text-slate-600">Management guidance</dt>
                    <dd>{dossier.management_guidance}</dd>
                  </div>
                )}
              </dl>
            </Card>
          )}

          {(bullCase.length > 0 || bearCase.length > 0 || redFlags.length > 0) && (
            <Card title="Bull, bear and red flags">
              <div className="grid gap-4 sm:grid-cols-3">
                <div>
                  <div className="mb-1 text-[10px] uppercase text-bull">Bull case</div>
                  <ul className="space-y-1 text-xs text-slate-300">
                    {bullCase.map((b, i) => (
                      <li key={i}>{b}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="mb-1 text-[10px] uppercase text-bear">Bear case</div>
                  <ul className="space-y-1 text-xs text-slate-300">
                    {bearCase.map((b, i) => (
                      <li key={i}>{b}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="mb-1 text-[10px] uppercase text-warn">Red flags</div>
                  <ul className="space-y-1 text-xs text-slate-300">
                    {redFlags.map((b, i) => (
                      <li key={i}>{b}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </Card>
          )}

          {citations.length > 0 && (
            <Card title="Sources" subtitle="Every claim above carries one of these">
              <ul className="space-y-1 text-[11px]">
                {citations.map((c: any, i: number) => (
                  <li key={i} className="text-slate-500">
                    {c.source_url ? (
                      <a
                        href={c.source_url}
                        target="_blank"
                        rel="noopener noreferrer nofollow"
                        className="text-accent hover:underline"
                      >
                        {c.source_name ?? c.source_url}
                      </a>
                    ) : (
                      (c.source_name ?? JSON.stringify(c))
                    )}
                  </li>
                ))}
              </ul>
            </Card>
          )}

          {dossier.stripped_claims?.length > 0 && (
            <Card
              title={`${dossier.stripped_claims.length} claim${dossier.stripped_claims.length === 1 ? '' : 's'} stripped`}
              subtitle="Removed for lacking a citation, not shown as fact"
            >
              <ul className="space-y-1 text-[11px] text-slate-600">
                {dossier.stripped_claims.map((s: string, i: number) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      ) : null}
    </div>
  )
}
