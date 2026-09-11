import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, type SearchMatch } from '../lib/api'
import { Card, Empty } from '../components/ui'

/**
 * Browse and filter the whole universe.
 *
 * The header search is for "I know what I want". This page is for "show me
 * what there is" — the whole covered universe, filtered by sector, which is
 * the other half of being able to find a stock at all.
 *
 * The query lives in the URL so a filtered view can be shared or bookmarked,
 * and the back button does what you expect.
 */
export default function Search() {
  const [params, setParams] = useSearchParams()
  const query = params.get('q') ?? ''
  const sector = params.get('sector') ?? 'all'

  const [results, setResults] = useState<SearchMatch[]>([])
  const [sectors, setSectors] = useState<{ sector: string; count: number }[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(0)

  useEffect(() => {
    const sequence = ++latest.current
    setLoading(true)
    setError(null)

    const timer = setTimeout(() => {
      api
        .search(query, 60, sector)
        .then((data) => {
          // Discard a response for a query the user has already moved past.
          if (sequence !== latest.current) return
          setResults(data.results)
          setSectors(data.sectors)
        })
        .catch((err: any) => {
          if (sequence === latest.current) setError(err?.message ?? 'Search failed.')
        })
        .finally(() => {
          if (sequence === latest.current) setLoading(false)
        })
    }, 150)

    return () => clearTimeout(timer)
  }, [query, sector])

  const update = (next: { q?: string; sector?: string }) => {
    const merged = new URLSearchParams(params)
    if (next.q !== undefined) {
      next.q ? merged.set('q', next.q) : merged.delete('q')
    }
    if (next.sector !== undefined) {
      next.sector === 'all' ? merged.delete('sector') : merged.set('sector', next.sector)
    }
    setParams(merged, { replace: true })
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">Find a stock</h1>
        <p className="text-xs text-slate-500">
          Search by ticker, company name, sector or initials across the whole universe.
        </p>
      </div>

      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <input
            autoFocus
            value={query}
            onChange={(e) => update({ q: e.target.value })}
            placeholder="e.g. TCS, HDFC Bank, pharma"
            className="min-w-56 flex-1 rounded-md border border-edge bg-ink-900 px-3 py-2 text-sm text-slate-200 outline-none placeholder:text-slate-600 focus:border-accent"
          />
          <select
            value={sector}
            onChange={(e) => update({ sector: e.target.value })}
            className="rounded border border-edge bg-ink-700 px-2 py-2 text-xs text-slate-300"
          >
            <option value="all">All sectors</option>
            {sectors.map((s) => (
              <option key={s.sector} value={s.sector}>
                {s.sector} ({s.count})
              </option>
            ))}
          </select>
        </div>

        {sectors.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5 border-t border-edge pt-3">
            <button
              onClick={() => update({ sector: 'all' })}
              className={`rounded border px-2 py-0.5 text-[11px] transition ${
                sector === 'all'
                  ? 'border-accent/40 bg-accent/10 text-accent'
                  : 'border-edge text-slate-500 hover:text-slate-300'
              }`}
            >
              all
            </button>
            {sectors.map((s) => (
              <button
                key={s.sector}
                onClick={() => update({ sector: s.sector })}
                className={`rounded border px-2 py-0.5 text-[11px] transition ${
                  sector === s.sector
                    ? 'border-accent/40 bg-accent/10 text-accent'
                    : 'border-edge text-slate-500 hover:text-slate-300'
                }`}
              >
                {s.sector}
              </button>
            ))}
          </div>
        )}
      </Card>

      {error && (
        <div className="rounded-md border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bear">
          {error}
        </div>
      )}

      <Card
        title={
          loading
            ? 'searching…'
            : `${results.length} result${results.length === 1 ? '' : 's'}`
        }
        subtitle={query ? `for "${query}"` : 'showing the head of the universe'}
      >
        {!results.length && !loading ? (
          <Empty
            message={
              query
                ? `Nothing matches "${query}"${sector !== 'all' ? ` in ${sector}` : ''}.`
                : 'No stocks available.'
            }
          />
        ) : (
          <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {results.map((r) => (
              <Link
                key={r.symbol}
                to={`/stock/${r.symbol}`}
                className="flex items-center justify-between gap-3 rounded border border-edge bg-ink-900 px-3 py-2 transition hover:border-accent/50"
              >
                <span className="min-w-0">
                  <span className="block text-xs font-medium text-slate-100">
                    {r.symbol}
                  </span>
                  <span className="block truncate text-[11px] text-slate-500">
                    {r.name}
                  </span>
                </span>
                <span className="shrink-0 text-right">
                  <span className="block text-[10px] text-slate-500">{r.sector}</span>
                  {r.matched_on !== 'browse' && (
                    <span className="block text-[10px] text-slate-700">
                      {r.matched_on}
                    </span>
                  )}
                </span>
              </Link>
            ))}
          </div>
        )}
      </Card>
    </div>
  )
}
