import { useEffect, useState } from 'react'
import {
  api,
  type FilteredCorrection,
  type FilteredOwnership,
  type FilteredResult,
  type FilteredRow,
} from '../lib/api'
import { ActionChip, Button, Card, SymbolLink } from './ui'

/**
 * Ask for a Top 10 of a particular kind, answered by /api/picks/filtered.
 *
 * Three things this page has to make visible, because the backend decides them and a
 * user cannot otherwise tell:
 *
 * **How the query was read.** "Read as" lists the filters the system understood, each
 * one correctable in a click (change the sector, change the size, or drop it). A reader
 * that turns "mid tire companies" into Auto + mid is only harmless if the person sees it.
 *
 * **Which names are exact and which are not.** Every row matches every filter. When
 * nothing does, the main list is empty, the filter that emptied it is named, and the
 * nearest real names sit in a separate section that says they do not satisfy the query.
 *
 * **That research is still running.** A `partial` answer is real but incomplete; the
 * page polls the same request until it finishes.
 */
const EXAMPLES = ['chemical companies', 'top 10 mid cap banks', 'large cap IT', 'pharma']

const POLL_MS = 4000
const POLL_MAX_MS = 10 * 60 * 1000

const VERDICT_STYLE: Record<string, string> = {
  approve: 'border-bull/30 text-bull',
  flag: 'border-warn/30 text-warn',
  reject: 'border-bear/30 text-bear',
  unavailable: 'border-edge text-slate-500',
}

export function FilteredPicks({
  onActive,
}: {
  /** True while a filtered answer replaces the desk's own Top 10. */
  onActive: (active: boolean) => void
}) {
  const [query, setQuery] = useState('')
  const [result, setResult] = useState<FilteredResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const ask = async (text: string, correct?: FilteredCorrection) => {
    if (text.trim().length < 2) return
    setBusy(true)
    setError(null)
    try {
      const out = await api.filteredPicks(text.trim(), correct)
      setResult(out)
      onActive(true)
    } catch (err: any) {
      setError(err?.message ?? 'The query could not be run.')
    } finally {
      setBusy(false)
    }
  }

  // A partial answer keeps researching on the server; fetch the same request until it is done.
  const pendingId = result?.status === 'partial' ? result.request_id : null
  useEffect(() => {
    if (!pendingId) return
    const started = Date.now()
    const timer = setInterval(async () => {
      if (Date.now() - started > POLL_MAX_MS) return clearInterval(timer)
      try {
        const next = await api.filteredResult(pendingId)
        setResult(next)
        if (next.status !== 'partial') clearInterval(timer)
      } catch {
        clearInterval(timer)
      }
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [pendingId])

  const clear = () => {
    setResult(null)
    onActive(false)
  }

  return (
    <div className="space-y-4">
      <form
        className="flex flex-wrap items-center gap-2"
        onSubmit={(e) => {
          e.preventDefault()
          ask(query)
        }}
      >
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask for a Top 10, e.g. “top 10 mid cap chemical companies”"
          maxLength={200}
          aria-label="Filtered Top 10 query"
          className="min-w-[16rem] flex-1 rounded border border-edge bg-ink-700 px-3 py-2 text-sm text-slate-200 placeholder:text-slate-600"
        />
        <Button busy={busy}>
          Rank
        </Button>
        {result && (
          <button
            type="button"
            onClick={clear}
            className="rounded border border-edge px-2 py-2 text-xs text-slate-300 transition hover:border-accent/50 hover:text-accent"
          >
            ← back to the desk's Top 10
          </button>
        )}
      </form>
      {!result && (
        <div className="flex flex-wrap gap-2 text-[11px] text-slate-500">
          Try:
          {EXAMPLES.map((e) => (
            <button
              key={e}
              type="button"
              onClick={() => {
                setQuery(e)
                ask(e)
              }}
              className="rounded border border-edge px-1.5 py-0.5 hover:text-slate-300"
            >
              {e}
            </button>
          ))}
        </div>
      )}

      {error && (
        <div className="rounded-md border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bear">
          {error}
        </div>
      )}

      {result && <FilteredAnswer result={result} busy={busy} ask={ask} />}
    </div>
  )
}

function FilteredAnswer({
  result,
  busy,
  ask,
}: {
  result: FilteredResult
  busy: boolean
  ask: (text: string, correct?: FilteredCorrection) => void
}) {
  const f = result.read_as.filters
  const again = (correct: FilteredCorrection) => ask(result.query, correct)
  const bands =
    typeof result.size_bands === 'string' ? result.size_bands : result.size_bands?.label
  const ignored = result.read_as.ignored
    .map((i) => (typeof i === 'string' ? i : `${i.text} (${i.why})`))
    // The backend already prefixes some entries; ranking words ("top") are not information.
    .map((t) => t.replace(/^Ignored:\s*/i, ''))
    .filter((t) => !t.includes('a ranking word'))
    // The reader's own status is shown as a notice, not among the words it ignored.

  return (
    <div className="space-y-4">
      <div>
        <h2 className="text-lg font-semibold text-white">{result.label}</h2>
        <p className="text-xs text-slate-500">{result.message}</p>
        {/* Only when something was ranked: an unavailable filter or an empty list ranked nothing.
            A partial answer has ranked its names even if none has finished research yet. */}
        {result.ranked_for && result.status !== 'refused' && !result.unavailable &&
          (result.rows.length > 0 || result.status === 'partial') && (
          <p className="mt-1 text-[11px] text-slate-500" data-testid="ranked-for">
            Ranked for: <span className="text-slate-300">{result.ranked_for}</span>
            {result.pipeline?.order_by === 'ranker' && " · in the desk ranker's order"}
          </p>
        )}
        {result.pipeline?.unavailable.map((u) => (
          <p key={u.id} className="mt-1 text-[11px] text-warn">
            {u.id} unavailable: {u.why}
          </p>
        ))}
        {result.pipeline?.conflicts.map((c) => (
          <p key={c} className="mt-1 text-[11px] text-slate-500">
            {c}
          </p>
        ))}
      </div>

      {/* A filter whose data is missing: "cannot say", shown as the API gives it - never as 0 results. */}
      {result.unavailable && (
        <div
          className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn"
          role="alert"
          data-testid="filter-unavailable"
        >
          <strong>Not available{result.unavailable.filter ? ` (${result.unavailable.filter})` : ''}:</strong>{' '}
          {result.unavailable.reason}
        </div>
      )}

      {/* A reading by keywords is less forgiving than one by the model: say so before the chips. */}
      {result.read_as.reader?.notice && (
        <div
          className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn"
          role="note"
          data-testid="reader-notice"
        >
          <strong>{result.read_as.reader.notice}.</strong>{' '}
          <span className="text-slate-400">
            {result.read_as.reader.model === 'failed'
              ? 'The AI reader did not answer, so only the words it knows were understood.'
              : 'No AI reader is configured, so only the words it knows were understood.'}{' '}
            Check the “Read as” line below and correct it if it is wrong.
          </span>
        </div>
      )}

      {/* ---------------------------------------------------------- read as */}
      <div
        className="flex flex-wrap items-center gap-2 rounded-md border border-edge bg-ink-800 px-3 py-2 text-xs"
        data-testid="read-as"
      >
        <span className="text-[10px] uppercase text-slate-600">Read as</span>
        {[...f.sectors, ...f.industries].map((s) => (
          <Chip key={s} user={result.read_as.sources.sectors === 'user'}>
            {result.options?.sectors.length ? (
              <select
                value={s}
                disabled={busy}
                aria-label="Change sector"
                onChange={(e) => again({ sector: e.target.value })}
                className="bg-transparent text-slate-200"
              >
                {[...new Set([s, ...result.options.sectors])].map((o) => (
                  <option key={o} value={o} className="bg-ink-700">
                    {o}
                  </option>
                ))}
              </select>
            ) : (
              s
            )}
            <Drop label={`Remove ${s}`} disabled={busy} onClick={() => again({ drop: ['sector'] })} />
          </Chip>
        ))}
        {f.size && (
          <Chip user={result.read_as.sources.size === 'user'}>
            <select
              value={f.size}
              disabled={busy}
              aria-label="Change size"
              onChange={(e) => again({ size: e.target.value })}
              className="bg-transparent text-slate-200"
            >
              {(result.options?.sizes ?? ['large', 'mid', 'small']).map((o) => (
                <option key={o} value={o} className="bg-ink-700">
                  {o} cap
                </option>
              ))}
            </select>
            <Drop label="Remove size" disabled={busy} onClick={() => again({ drop: ['size'] })} />
          </Chip>
        )}
        {f.preset && (
          <Chip user={result.read_as.sources.preset === 'user'}>
            {f.preset.replace('preset.', '')}
            <Drop label="Remove preset" disabled={busy} onClick={() => again({ drop: ['preset'] })} />
          </Chip>
        )}
        {(f.tilts ?? []).length > 0 && (
          <Chip>
            tilted to {(f.tilts ?? []).map((t) => t.replace('tilt.', '')).join(' + ')}
            <Drop label="Remove tilt" disabled={busy} onClick={() => again({ drop: ['tilts'] })} />
          </Chip>
        )}
        {f.ownership && (
          <Chip user={result.read_as.sources.ownership === 'user'}>
            {f.ownership.toUpperCase()}
            <Drop label="Remove ownership" disabled={busy} onClick={() => again({ drop: ['ownership'] })} />
          </Chip>
        )}
        {f.horizon && f.horizon !== 'swing' && (
          <Chip>{f.horizon === 'long' ? 'long term' : f.horizon}</Chip>
        )}
        {result.read_as.constraints.map((c) => (
          <Chip key={c}>
            {c}
            <Drop label={`Remove ${c}`} disabled={busy} onClick={() => again({ drop: [c] })} />
          </Chip>
        ))}
        {!f.sectors.length && !f.industries.length && !f.size && !f.preset && !f.ownership &&
          !(f.tilts ?? []).length && !result.read_as.constraints.length &&
          (!f.horizon || f.horizon === 'swing') && (
          <span className="text-warn">nothing understood</span>
        )}
        {(result.read_as.corrections ?? []).length > 0 && (
          <span className="text-slate-400" data-testid="corrections">
            Read {(result.read_as.corrections ?? []).map((c) => `“${c.from}” as “${c.to}”`).join(', ')}
          </span>
        )}
        {ignored.length > 0 && (
          <span className="text-slate-500">Ignored: {ignored.join('; ')}</span>
        )}
        {bands && <span className="ml-auto text-[10px] text-slate-600">{bands}</span>}
      </div>

      {result.trace && result.status !== 'refused' && <HowRanked result={result} />}

      {result.status === 'partial' && (
        <div
          className="rounded-md border border-accent/40 bg-accent/10 px-3 py-2 text-xs text-accent"
          role="status"
        >
          Researching {result.meta.pending} more name{result.meta.pending === 1 ? '' : 's'} — the
          list below is real but not complete yet, and updates by itself.
        </div>
      )}

      {/* ---------------------------------------------------------- the rows */}
      {result.rows.length > 0 && (
        <div className="grid gap-3 xl:grid-cols-2">
          {result.rows.map((r) => (
            <RowCard key={r.symbol} row={r} />
          ))}
        </div>
      )}

      {result.rejected.length > 0 && (
        <Card title={`${result.rejected.length} rejected on cited evidence`} subtitle="Replaced by the next name in the algorithm's order">
          <ul className="space-y-1 text-xs text-slate-400">
            {result.rejected.map((r) => (
              <li key={r.symbol}>
                <SymbolLink symbol={r.symbol} /> <span className="text-slate-600">#{r.algo_rank}</span> —{' '}
                {r.reason}
              </li>
            ))}
          </ul>
        </Card>
      )}

      {/* Beginner: names a safety check removed or could not run - never shown among the picks. */}
      {result.left_out_for_safety && result.left_out_for_safety.names.length > 0 && (
        <Card
          title={`Left out for safety — ${result.left_out_for_safety.names.length} not shown`}
          subtitle={`${result.left_out_for_safety.failed} failed a check · ${result.left_out_for_safety.could_not_check} could not be checked (missing data is not a pass)`}
        >
          <ul className="space-y-1 text-xs text-slate-400" data-testid="left-out-for-safety">
            {result.left_out_for_safety.names.map((n) => (
              <li key={n.symbol}>
                <SymbolLink symbol={n.symbol} />{' '}
                <span className={n.kind === 'failed' ? 'text-bear' : 'text-warn'}>
                  {n.kind === 'failed' ? 'failed' : 'could not check'}: {n.checks.join(', ')}
                </span>{' '}
                — {n.reason}
              </li>
            ))}
          </ul>
        </Card>
      )}

      {/* ------------------------------------------------ closest matches */}
      {result.closest.options.length > 0 && (
        <Card
          title="Closest matches — these do NOT satisfy your query"
          subtitle={
            result.closest.emptied_by
              ? `The filter that emptied the list: ${result.closest.emptied_by}`
              : undefined
          }
        >
          <ul className="space-y-2 text-xs">
            {result.closest.options.map((o) => (
              <li key={o.dropped}>
                <div className="text-slate-300">
                  {o.label} <span className="text-slate-600">· {o.count} real names</span>
                </div>
                <div className="mt-1 flex flex-wrap gap-2">
                  {o.symbols.slice(0, 12).map((s) => (
                    <SymbolLink key={s} symbol={s} />
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </Card>
      )}

      {(result.unchecked ?? []).length > 0 && (
        <Card
          title={`Could not check — ${(result.unchecked ?? []).length} not shown as matches`}
          subtitle="These match your other filters, but the value a filter needs is unknown"
        >
          <ul className="space-y-1 text-xs text-slate-400" data-testid="unchecked">
            {(result.unchecked ?? []).slice(0, 30).map((u) => (
              <li key={u.symbol}>
                <SymbolLink symbol={u.symbol} /> — {u.reason}
              </li>
            ))}
          </ul>
        </Card>
      )}

      {/* The message promises these are "listed separately": they are, with each one's reason. */}
      {result.unrankable.length > 0 && (
        <details className="text-[11px] text-slate-500" data-testid="unrankable">
          <summary className="cursor-pointer text-slate-400">
            {result.unrankable.length} matching name{result.unrankable.length === 1 ? '' : 's'}{' '}
            could not be ranked — show why
          </summary>
          <ul className="mt-2 space-y-0.5">
            {result.unrankable.map((u, i) => (
              <li key={u.symbol ?? i}>
                {u.symbol ? <SymbolLink symbol={u.symbol} /> : '—'} — {u.reason ?? 'no reason given'}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

function Chip({ children, user }: { children: React.ReactNode; user?: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 ${
        user ? 'border-accent/50 text-accent' : 'border-edge text-slate-200'
      }`}
      title={user ? 'Set by you' : undefined}
    >
      {children}
    </span>
  )
}

function Drop({ label, onClick, disabled }: { label: string; onClick: () => void; disabled: boolean }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="text-slate-500 hover:text-bear disabled:opacity-40"
    >
      ✕
    </button>
  )
}

/**
 * Who says this is a PSU / MNC. DIPAM's list is authoritative for PSU and is cited with the date it
 * was read; the model's reading of the company's own description is labelled as such. When the
 * sources disagree, both claims are shown - never just the winner.
 */
function OwnershipNote({ ownership }: { ownership: FilteredOwnership }) {
  const dipam = ownership.claims.find((c) => c.source === 'dipam')
  const model = ownership.claims.find((c) => c.source === 'model')
  const label = ownership.class.toUpperCase()
  const primary =
    dipam?.listed
      ? `${label}, per DIPAM (retrieved ${dipam.retrieved_on ?? 'date unknown'})`
      : model?.class
        ? `${label}, per the company's own description (read by a model)`
        : label
  // Disagreement: the two sources name different classes, or the model says PSU and DIPAM's list
  // (which was available) does not have the company.
  const clash =
    dipam && model && model.class != null && (dipam.listed ? model.class !== 'psu' : model.class === 'psu')
  return (
    <div className="text-[11px]" data-testid="ownership-note" title={ownership.source ?? undefined}>
      <span className="text-slate-400">{primary}</span>
      {clash && dipam?.listed && (
        <div className="text-warn" data-testid="ownership-disagree">
          Sources disagree: the company's description was read as {model?.class?.toUpperCase()}
          {model?.parent ? ` (parent: ${model.parent})` : ''}; DIPAM lists it as a PSU.
        </div>
      )}
      {clash && !dipam?.listed && (
        <div className="text-warn" data-testid="ownership-disagree">
          Not on DIPAM's list (retrieved {dipam?.retrieved_on ?? 'date unknown'}) — a state or other
          PSU DIPAM does not cover, or a misreading. Quote: “{model?.quote}”
        </div>
      )}
    </div>
  )
}

function RowCard({ row }: { row: FilteredRow }) {
  const v = row.research
  return (
    <Card>
      <div className="mb-2 flex items-center gap-2">
        <span className="text-slate-600">#{row.rank}</span>
        <SymbolLink symbol={row.symbol} />
        <ActionChip action={row.action} />
        <span
          className={`rounded border px-1.5 py-0.5 text-[10px] ${VERDICT_STYLE[v.verdict] ?? VERDICT_STYLE.unavailable}`}
          title={v.cached ? 'Reused from an earlier identical question' : undefined}
        >
          research: {v.verdict}
        </span>
      </div>
      <div className="text-[11px] text-slate-500">
        {row.name} · {row.sector}
        {row.conviction != null && <> · conviction {row.conviction.toFixed(1)}</>}
        {row.profile_score != null && <> · profile score {row.profile_score.toFixed(1)}</>}
        {row.profile_rank != null && row.rank_range && (
          <span
            data-testid="rank-range"
            title="90% bootstrap range: the rank this name gets when the set of peers is resampled. It does not say whether the signal is real."
          >
            {' '}· scored #{row.profile_rank}
            {row.rank_range[0] === row.rank_range[1]
              ? ''
              : `, could be #${row.rank_range[0]}–#${row.rank_range[1]}`}
          </span>
        )}
      </div>
      {row.ownership && <OwnershipNote ownership={row.ownership} />}
      {row.profile_flag && <div className="text-[11px] text-warn">{row.profile_flag}</div>}
      {row.flags.filter((f) => f !== row.profile_flag).length > 0 && (
        <ul className="text-[11px] text-warn" data-testid="row-flags">
          {row.flags
            .filter((f) => f !== row.profile_flag)
            .map((f) => (
              <li key={f}>· {f}</li>
            ))}
        </ul>
      )}
      <p className="mt-2 text-xs text-slate-400">{row.reason}</p>
      {v.summary && <p className="mt-2 text-xs text-slate-300">{v.summary}</p>}
      {v.concerns.length > 0 && (
        <ul className="mt-2 space-y-0.5 text-[11px] text-warn">
          {v.concerns.map((c) => (
            <li key={c.claim}>
              · {c.claim} <span className="text-slate-600">[{c.cites.join(', ')}]</span>
            </li>
          ))}
        </ul>
      )}
      {v.uncited.length > 0 && (
        <ul className="mt-1 space-y-0.5 text-[11px] text-slate-500">
          {v.uncited.map((u) => (
            <li key={u}>· unverified: {u}</li>
          ))}
        </ul>
      )}
      {(v.overruled ?? []).length > 0 && (
        <ul className="mt-1 space-y-0.5 text-[11px] text-slate-500" data-testid="overruled">
          {(v.overruled ?? []).map((o) => (
            <li key={o.claim}>
              · overruled (disputes the {o.fact.replace(/_/g, ' ')} the data shows): {o.claim}{' '}
              <span className="text-slate-600">[{o.cites.join(', ')}]</span>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}

const STEP_LABEL: Record<string, string> = {
  'filter.sector': 'Sector / industry',
  'filter.size': 'Size band (AMFI cut-offs)',
  'filter.company': 'Company named',
  data_rules: 'Data rules',
  'score.profile': 'Scored by the profile',
  candidate_limit: 'Sent to research',
}

function stepLabel(step: string): string {
  if (STEP_LABEL[step]) return STEP_LABEL[step]
  if (step.startsWith('constraint.')) return `Filter: ${step.slice(11).replace(/_/g, ' ')}`
  if (step.startsWith('eligibility.')) return `${step.slice(12).replace('preset.', '')} rules`
  if (step.includes('.size_bands')) return `${step.split('.')[1]}: size bands`
  if (step.includes('.listed_within_')) return `${step.split('.')[1]}: listing date`
  return step
}

const signed = (x: number, dp = 2) => `${x >= 0 ? '+' : ''}${x.toFixed(dp)}`

/** Per row: each sleeve's and each measure's share of the profile score (weight x z). Exact for
 *  these linear profiles, so the parts add up to the score shown on the card. */
function WhyRanked({ rows }: { rows: FilteredRow[] }) {
  const scored = rows.filter((r) => (r.contributions ?? []).length > 0)
  if (!scored.length) return null
  return (
    <div className="mt-3" data-testid="why-ranked">
      <div className="mb-1 text-[10px] uppercase text-slate-600">
        Why each name ranked here (weight × standardised value; the parts sum to the score)
      </div>
      <ul className="space-y-1">
        {scored.map((r) => {
          const parts = r.contributions ?? []
          const total = parts.reduce((s, p) => s + p.contribution, 0)
          return (
            <li key={r.symbol}>
              <details>
                <summary className="cursor-pointer text-[11px] text-slate-400">
                  <span className="text-slate-300">#{r.rank} {r.symbol}</span>{' '}
                  <span className="tabular">{signed(total)}</span> ={' '}
                  {parts.map((p, i) => (
                    <span key={p.sleeve} className={`tabular ${p.contribution >= 0 ? 'text-bull/80' : 'text-bear/80'}`}>
                      {i > 0 ? ' ' : ''}
                      {p.sleeve.replace('_', ' ')} {signed(p.contribution)}
                    </span>
                  ))}
                </summary>
                <table className="mb-2 ml-4 mt-1 text-[11px]">
                  <thead>
                    <tr className="text-slate-600">
                      <th className="pr-3 text-left font-normal">measure</th>
                      <th className="pr-3 text-right font-normal">value</th>
                      <th className="pr-3 text-right font-normal" title="z-score, or a percentile rank mapped to the same scale when fewer than 20 names">
                        std.
                      </th>
                      <th className="pr-3 text-right font-normal">weight</th>
                      <th className="text-right font-normal">contribution</th>
                    </tr>
                  </thead>
                  <tbody>
                    {parts.flatMap((p) =>
                      p.measures.map((m) => (
                        <tr key={`${p.sleeve}-${m.feature}`} className="text-slate-400">
                          <td className="pr-3">
                            {p.sleeve.replace('_', ' ')} · {m.feature.replace(/_/g, ' ')}
                          </td>
                          <td className="tabular pr-3 text-right">{m.raw == null ? '—' : m.raw.toPrecision(3)}</td>
                          <td className="tabular pr-3 text-right">{signed(m.z)}</td>
                          <td className="tabular pr-3 text-right">{(p.weight * m.weight * 100).toFixed(1)}%</td>
                          <td className="tabular text-right">{signed(m.contribution, 3)}</td>
                        </tr>
                      )),
                    )}
                  </tbody>
                </table>
              </details>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

/** "How this was ranked": the numbers behind the list, all of them from the response. */
function HowRanked({ result }: { result: FilteredResult }) {
  const t = result.trace!
  // The weights actually applied (after momentum volatility scaling) when the trace has them.
  const weights = Object.entries(t.sleeve_weights ?? result.profile?.weights ?? {}).sort((a, b) => b[1] - a[1])
  const ms = t.momentum_scaling
  return (
    <details className="rounded-md border border-edge bg-ink-800 px-3 py-2 text-xs" data-testid="how-ranked">
      <summary className="cursor-pointer text-slate-300">How this was ranked</summary>
      <div className="mt-3 grid gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-[10px] uppercase text-slate-600">
            Profile {result.profile ? `· ${result.profile.id}` : ''}
          </div>
          {weights.length ? (
            <ul className="space-y-1">
              {weights.map(([sleeve, w]) => (
                <li key={sleeve} className="flex items-center gap-2">
                  <span className="w-16 text-slate-400">{sleeve.replace('_', ' ')}</span>
                  <span className="h-1.5 rounded bg-accent/70" style={{ width: `${Math.round(w * 160)}px` }} />
                  <span className="tabular text-slate-500">{(w * 100).toFixed(0)}%</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-slate-500">No profile: the desk ranker's order.</p>
          )}
          {result.profile?.source && <p className="mt-2 text-[11px] text-slate-600">{result.profile.source}</p>}
          {ms && (
            <p className="mt-2 text-[11px] text-slate-500" data-testid="momentum-scaling">
              {ms.multiplier != null && ms.recent_vol != null && ms.target_vol != null
                ? `Momentum weight ×${ms.multiplier.toFixed(2)}: momentum among these names (top third minus bottom third) ran its last six months at ` +
                  `${(ms.recent_vol * 100).toFixed(0)}% volatility against ${(ms.target_vol * 100).toFixed(0)}% ` +
                  `over its available history, and the other sleeves share the difference (Barroso & Santa-Clara 2015).`
                : `Momentum weight not volatility-scaled: ${ms.factor_days} days of momentum-factor history among these names (a year, and at least 9 names, are needed).`}
            </p>
          )}
          <p className="mt-2 text-[11px] text-slate-600">
            {result.pipeline?.order_by === 'profile_score'
              ? 'Ordered by the profile score; research decides in or out, never the order.'
              : "Ordered by the desk ranker; research decides in or out, never the order."}
          </p>
        </div>
        <div>
          <div className="mb-1 text-[10px] uppercase text-slate-600">From the universe to this list</div>
          <table className="w-full">
            <tbody>
              {t.steps.map((s) => (
                <tr key={s.step} className="border-t border-edge/50" title={s.note ?? s.constraint}>
                  <td className="py-1 text-slate-400">{stepLabel(s.step)}</td>
                  <td className="tabular py-1 text-right text-slate-500">{s.in}</td>
                  <td className="px-1 text-slate-600">→</td>
                  <td className="tabular py-1 text-right text-slate-300">{s.out}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      {(t.thin_sleeves ?? []).length > 0 && (
        <div className="mt-3" data-testid="thin-sleeves">
          <div className="mb-1 text-[10px] uppercase text-amber-500/80">Resting on a single measure</div>
          <ul className="space-y-0.5 text-[11px] text-amber-200/80">
            {(t.thin_sleeves ?? []).map((s) => (
              <li key={`${s.sector}-${s.sleeve}`}>{s.text}</li>
            ))}
          </ul>
        </div>
      )}
      <WhyRanked rows={result.rows} />
      {(t.caveats ?? []).length > 0 && (
        <div className="mt-3" data-testid="measure-caveats">
          <div className="mb-1 text-[10px] uppercase text-slate-600">Measures narrower than their name</div>
          <ul className="space-y-0.5 text-[11px] text-slate-400">
            {(t.caveats ?? []).map((c) => (
              <li key={c.feature}>{c.text}</li>
            ))}
          </ul>
        </div>
      )}
      {(t.dropped_features ?? []).length > 0 && (
        <div className="mt-3">
          <div className="mb-1 text-[10px] uppercase text-slate-600">Measures left out (too thinly measured)</div>
          <ul className="space-y-0.5 text-[11px] text-slate-500">
            {(t.dropped_features ?? []).map((d) => (
              <li key={d.feature}>
                {d.feature.replace(/_/g, ' ')}: measured for {d.measured} of {d.of}
                {d.note ? ` — ${d.note}` : ''}
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="mt-3 text-[10px] text-slate-600">
        Safety gates on every list: {t.gates.join(', ').replace(/_/g, ' ')} · plan {t.plan_hash?.slice(7, 19)}
      </p>
    </details>
  )
}
