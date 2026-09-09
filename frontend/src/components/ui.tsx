import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { Action, Pick, VerdictType } from '../lib/api'

export function Card({
  title,
  subtitle,
  right,
  action,
  children,
  className = '',
}: {
  title?: string
  subtitle?: string
  right?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}) {
  const trailing = right ?? action
  return (
    <section className={`rounded-lg border border-edge bg-ink-800 ${className}`}>
      {(title || trailing) && (
        <header className="flex items-center justify-between border-b border-edge px-4 py-2.5">
          <div>
            <h2 className="text-xs font-medium uppercase tracking-wider text-slate-400">
              {title}
            </h2>
            {subtitle && <p className="mt-0.5 text-[11px] text-slate-600">{subtitle}</p>}
          </div>
          {trailing}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  )
}

export function Stat({
  label,
  value,
  sub,
  tone = 'neutral',
}: {
  label: string
  value: string
  sub?: string
  tone?: 'neutral' | 'bull' | 'bear' | 'warn'
}) {
  const colour = { neutral: 'text-white', bull: 'text-bull', bear: 'text-bear', warn: 'text-warn' }[
    tone
  ]
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div>
      <div className={`tabular text-xl font-semibold ${colour}`}>{value}</div>
      {sub && <div className="text-[11px] text-slate-500">{sub}</div>}
    </div>
  )
}

const ACTION_STYLE: Record<Action, string> = {
  BUY: 'bg-bull/15 text-bull border-bull/30',
  ACCUMULATE: 'bg-accent/15 text-accent border-accent/30',
  WATCH: 'bg-warn/15 text-warn border-warn/30',
  AVOID: 'bg-bear/15 text-bear border-bear/30',
  // R-5: "we could not form a view" is a different statement from "we looked
  // and decided to wait", and must not be styled as a soft WATCH.
  INSUFFICIENT_DATA: 'bg-ink-600 text-slate-400 border-edge',
}

export function ActionChip({ action }: { action: Action }) {
  return (
    <span className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${ACTION_STYLE[action]}`}>
      {action}
    </span>
  )
}

const VERDICT_STYLE: Record<VerdictType, string> = {
  ADD: 'bg-bull/15 text-bull border-bull/30',
  HOLD: 'bg-slate-500/15 text-slate-300 border-slate-500/30',
  TRIM: 'bg-warn/15 text-warn border-warn/30',
  EXIT: 'bg-bear/15 text-bear border-bear/30',
}

export function VerdictChip({ verdict }: { verdict: VerdictType }) {
  return (
    <span
      className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${VERDICT_STYLE[verdict]}`}
    >
      {verdict}
    </span>
  )
}

export function Meter({ value, max = 100 }: { value: number; max?: number }) {
  const pct = Math.max(0, Math.min(100, (value / max) * 100))
  const colour = pct >= 70 ? 'bg-bull' : pct >= 45 ? 'bg-accent' : pct >= 35 ? 'bg-warn' : 'bg-bear'
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-ink-600">
      <div className={`h-full rounded-full ${colour}`} style={{ width: `${pct}%` }} />
    </div>
  )
}

/** Per-analyst contribution. Width is the fused weight, colour is the score. */
export function AgentBars({ breakdown }: { breakdown: Pick['agent_breakdown'] }) {
  const entries = Object.entries(breakdown || {})
  if (!entries.length) return <div className="text-xs text-slate-600">no analyst coverage</div>
  return (
    <div className="space-y-1.5">
      {entries.map(([agent, v]) => (
        <div key={agent} className="flex items-center gap-2">
          <span className="w-20 shrink-0 text-[11px] capitalize text-slate-500">{agent}</span>
          <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-ink-600">
            <div
              className={`h-full ${v.score >= 60 ? 'bg-bull' : v.score >= 45 ? 'bg-accent' : 'bg-bear'}`}
              style={{ width: `${v.score}%` }}
            />
          </div>
          <span className="tabular w-8 text-right text-[11px] text-slate-400">
            {v.score.toFixed(0)}
          </span>
          <span className="tabular w-10 text-right text-[10px] text-slate-600">
            ×{v.weight.toFixed(2)}
          </span>
        </div>
      ))}
    </div>
  )
}

export function Money({ value, decimals = 2 }: { value: number; decimals?: number }) {
  return (
    <span className="tabular">
      {value.toLocaleString('en-IN', {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })}
    </span>
  )
}

export function Pct({ value }: { value: number }) {
  const tone = value > 0 ? 'text-bull' : value < 0 ? 'text-bear' : 'text-slate-400'
  return (
    <span className={`tabular ${tone}`}>
      {value > 0 ? '+' : ''}
      {value.toFixed(2)}%
    </span>
  )
}

export function SymbolLink({ symbol }: { symbol: string }) {
  return (
    <Link to={`/stock/${symbol}`} className="font-medium text-white hover:text-accent">
      {symbol}
    </Link>
  )
}

export function Empty({ message, action }: { message: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-3 py-12 text-center">
      <p className="text-sm text-slate-500">{message}</p>
      {action}
    </div>
  )
}

export function Button({
  children,
  onClick,
  busy,
  variant = 'primary',
}: {
  children: ReactNode
  onClick?: () => void
  busy?: boolean
  variant?: 'primary' | 'ghost'
}) {
  const style =
    variant === 'primary'
      ? 'bg-accent/90 text-ink-900 hover:bg-accent'
      : 'border border-edge text-slate-300 hover:bg-ink-700'
  return (
    <button
      onClick={onClick}
      disabled={busy}
      className={`rounded-md px-3 py-1.5 text-xs font-medium transition disabled:opacity-50 ${style}`}
    >
      {busy ? 'working…' : children}
    </button>
  )
}
