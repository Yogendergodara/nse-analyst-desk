import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, type SearchMatch } from '../lib/api'

/**
 * Global stock search.
 *
 * The product could only show you the ten names it chose. If you wanted to look
 * at a stock you already cared about, there was no way in — which is a strange
 * gap in something whose whole job is telling you about stocks.
 *
 * Three details that decide whether a search box is usable:
 *
 * **Debounced**, so it does not fire a request per keystroke.
 *
 * **Race-guarded.** Responses can arrive out of order — a slow query for "h"
 * landing after a fast one for "hdfc" would replace the right results with the
 * wrong ones. Each request carries a sequence number and stale ones are
 * discarded.
 *
 * **Keyboard-first.** Arrow keys and Enter, because anyone using this more than
 * once will not want the mouse.
 */
export function SearchBar() {
  const navigate = useNavigate()
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<SearchMatch[]>([])
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState(0)
  const [loading, setLoading] = useState(false)

  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const latest = useRef(0)

  // Ctrl/Cmd-K focuses the box from anywhere.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        input.current?.focus()
        setOpen(true)
      }
      if (event.key === 'Escape') setOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // Close when the click lands outside.
  useEffect(() => {
    const onClick = (event: MouseEvent) => {
      if (box.current && !box.current.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', onClick)
    return () => document.removeEventListener('mousedown', onClick)
  }, [])

  useEffect(() => {
    if (!open) return

    const sequence = ++latest.current
    setLoading(true)

    const timer = setTimeout(() => {
      api
        .search(query, 8)
        .then((data) => {
          // A response for an older query must never overwrite a newer one.
          if (sequence !== latest.current) return
          setResults(data.results)
          setActive(0)
        })
        .catch(() => {
          if (sequence === latest.current) setResults([])
        })
        .finally(() => {
          if (sequence === latest.current) setLoading(false)
        })
    }, 150)

    return () => clearTimeout(timer)
  }, [query, open])

  const go = (symbol: string) => {
    setOpen(false)
    setQuery('')
    navigate(`/stock/${symbol}`)
  }

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (!results.length) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActive((i) => (i + 1) % results.length)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActive((i) => (i - 1 + results.length) % results.length)
    } else if (event.key === 'Enter') {
      event.preventDefault()
      go(results[active].symbol)
    }
  }

  const placeholder = useMemo(
    () => (navigator.platform.includes('Mac') ? 'Search  ⌘K' : 'Search  Ctrl+K'),
    [],
  )

  return (
    <div ref={box} className="relative w-64">
      <input
        ref={input}
        value={query}
        onChange={(e) => {
          setQuery(e.target.value)
          setOpen(true)
        }}
        onFocus={() => setOpen(true)}
        onKeyDown={onKeyDown}
        placeholder={placeholder}
        className="w-full rounded-md border border-edge bg-ink-900 px-3 py-1.5 text-xs text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-accent"
      />

      {open && (
        <div className="absolute z-30 mt-1 w-full overflow-hidden rounded-md border border-edge bg-ink-800 shadow-xl">
          {loading && !results.length ? (
            <div className="px-3 py-3 text-xs text-slate-500">searching…</div>
          ) : !results.length ? (
            <div className="px-3 py-3 text-xs text-slate-500">
              {query ? `Nothing matches "${query}".` : 'Type a ticker, name or sector.'}
            </div>
          ) : (
            <ul>
              {results.map((r, i) => (
                <li key={r.symbol}>
                  <button
                    onMouseEnter={() => setActive(i)}
                    onClick={() => go(r.symbol)}
                    className={`flex w-full items-center justify-between gap-3 px-3 py-2 text-left transition ${
                      i === active ? 'bg-ink-600' : 'hover:bg-ink-700'
                    }`}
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
                      <span className="block text-[10px] text-slate-700">
                        {r.matched_on}
                      </span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  )
}
