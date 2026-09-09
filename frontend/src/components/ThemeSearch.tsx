import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type ThemeResolution, type ThemedResult } from '../lib/api'
import { Button, Card } from './ui'

/**
 * Ask for a Top 10 of a particular kind.
 *
 * Distinct from the header search, which finds *a company*. This asks a
 * question — "pharma with low debt", "high growth IT under 30 PE" — and runs
 * the same funnel over whatever the query selected.
 *
 * The preview is the important part of the interface. A free-text box that
 * silently reinterprets what you typed is worse than a set of dropdowns; this
 * shows the filter it understood, and which words it could not use, *before*
 * you commit to a run. If the system heard something different from what you
 * meant, you find out in a keystroke rather than in the results.
 */
const EXAMPLES = [
  'pharma with low debt',
  'banking with strong roce',
  'high growth IT under 30 PE',
  'auto with low leverage',
]

export function ThemeSearch({
  onResult,
}: {
  onResult: (result: ThemedResult | null) => void
}) {
  const [query, setQuery] = useState('')
  const [preview, setPreview] = useState<ThemeResolution | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(0)

  useEffect(() => {
    if (!query.trim()) {
      setPreview(null)
      return
    }

    const sequence = ++latest.current
    const timer = setTimeout(() => {
      api
        .themedPreview(query)
        .then((data) => {
          // A preview for a query the user has moved past must not replace a
          // newer one — responses can arrive out of order.
          if (sequence === latest.current) setPreview(data)
        })
        .catch(() => {
          if (sequence === latest.current) setPreview(null)
        })
    }, 200)

    return () => clearTimeout(timer)
  }, [query])

  async function run() {
    if (!query.trim()) return
    setBusy(true)
    setError(null)
    try {
      onResult(await api.themedRun(query))
    } catch (err: any) {
      setError(err?.message ?? 'That query could not be run.')
      onResult(null)
    } finally {
      setBusy(false)
    }
  }

  const constraints = preview?.intent.constraints ?? []
  const unmatched = preview?.intent.unmatched_terms ?? []

  return (
    <Card
      title="Ask for a Top 10"
      subtitle="A kind of stock, not a company — the same funnel, run over what you asked for"
    >
      <div className="flex flex-wrap items-center gap-2">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && run()}
          placeholder="e.g. pharma with low debt"
          className="min-w-56 flex-1 rounded-md border border-edge bg-ink-900 px-3 py-2 text-sm text-slate-200 outline-none placeholder:text-slate-600 focus:border-accent"
        />
        <Button onClick={run} busy={busy}>
          Rank these
        </Button>
      </div>

      {!query && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {EXAMPLES.map((e) => (
            <button
              key={e}
              onClick={() => setQuery(e)}
              className="rounded border border-edge px-2 py-0.5 text-[11px] text-slate-500 transition hover:border-accent/50 hover:text-accent"
            >
              {e}
            </button>
          ))}
        </div>
      )}

      {/* What the system understood, before anything is run. */}
      {preview && (
        <div className="mt-3 space-y-2 border-t border-edge pt-3 text-[11px]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-slate-600">Understood as</span>
            {preview.intent.sectors.map((s) => (
              <span
                key={s}
                className="rounded border border-accent/30 bg-accent/10 px-1.5 py-0.5 text-accent"
              >
                {s}
              </span>
            ))}
            {constraints.map((c) => (
              <span
                key={c.field + c.operator}
                className="rounded border border-edge px-1.5 py-0.5 text-slate-400"
              >
                {c.describe}
              </span>
            ))}
            {!preview.intent.sectors.length && !constraints.length && (
              <span className="text-slate-600">nothing yet</span>
            )}
          </div>

          {unmatched.length > 0 && (
            <p className="text-warn">
              Could not use: {unmatched.join(', ')} — not a sector, company or measure
              this universe can be filtered by.
            </p>
          )}

          <p className={preview.rankable ? 'text-slate-500' : 'text-warn'}>
            <strong className="tabular">{preview.count}</strong> stock
            {preview.count === 1 ? '' : 's'} match
            {preview.rankable ? '. Ready to rank.' : ` — ${preview.reason}`}
            {preview.ordered_by && (
              <span className="text-slate-600"> Listed by {preview.ordered_by}.</span>
            )}
          </p>
        </div>
      )}

      {error && <p className="mt-3 text-xs text-bear">{error}</p>}
    </Card>
  )
}

/**
 * The result when a theme was too small to rank.
 *
 * Shown as a plain list with its numbers, and deliberately not styled like the
 * Top 10 — presenting eight names as a ranked selection would claim work the
 * system did not do.
 */
export function ThemeMatches({ result }: { result: ThemedResult }) {
  if (result.ranked || !result.matches.length) return null

  return (
    <Card
      title={`${result.matches.length} match${result.matches.length === 1 ? '' : 'es'}`}
      subtitle="Too few to rank cross-sectionally — listed, not ranked"
    >
      <p className="mb-3 text-[11px] text-warn">{result.resolution.reason}</p>

      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-edge text-left text-[10px] uppercase text-slate-600">
              <th className="pb-2 font-medium">Symbol</th>
              <th className="pb-2 font-medium">Name</th>
              <th className="pb-2 font-medium">Sector</th>
              <th className="pb-2 text-right font-medium">PE</th>
              <th className="pb-2 text-right font-medium">Debt/Eq</th>
              <th className="pb-2 text-right font-medium">ROCE</th>
            </tr>
          </thead>
          <tbody>
            {result.matches.map((m) => (
              <tr key={m.symbol} className="border-b border-edge/40 last:border-0">
                <td className="py-1.5">
                  <Link to={`/stock/${m.symbol}`} className="text-accent hover:underline">
                    {m.symbol}
                  </Link>
                </td>
                <td className="py-1.5 text-slate-400">{m.name}</td>
                <td className="py-1.5 text-slate-500">{m.sector}</td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {m.fundamentals?.pe?.toFixed(1) ?? '—'}
                </td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {m.fundamentals?.debt_equity?.toFixed(2) ?? '—'}
                </td>
                <td className="tabular py-1.5 text-right text-slate-400">
                  {m.fundamentals?.roce?.toFixed(1) ?? '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
