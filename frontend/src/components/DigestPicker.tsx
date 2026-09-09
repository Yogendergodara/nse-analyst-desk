import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Card } from './ui'

/**
 * Scheduled digests.
 *
 * Where throttled and quiet-hours alerts go, so nothing is lost — only batched.
 * The slots fire in the user's own timezone, which is why this shows the
 * timezone next to them: 08:45 is a different instant in London, and a user who
 * does not know which clock is being used cannot tell whether the schedule is
 * right for them.
 */
const SLOTS = [
  { id: 'pre_open', label: 'Pre-open brief', at: '08:45', why: 'before the session starts' },
  { id: 'mid_session', label: 'Mid-session pulse', at: '12:30', why: 'positions moving today' },
  { id: 'post_close', label: 'Post-close wrap', at: '16:15', why: 'what happened and why' },
] as const

export function DigestPicker() {
  const [selected, setSelected] = useState<string[]>([])
  const [timezone, setTimezone] = useState<string>('Asia/Kolkata')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [saved, setSaved] = useState(false)

  useEffect(() => {
    api
      .notifyPrefs()
      .then((prefs) => {
        setSelected(prefs.digests ?? [])
        setTimezone(prefs.timezone ?? 'Asia/Kolkata')
      })
      .catch(() => {})
  }, [])

  async function save(next: string[]) {
    setSelected(next)
    setBusy(true)
    setError(null)
    setSaved(false)
    try {
      await api.setQuietHours({ digests: next })
      setSaved(true)
      setTimeout(() => setSaved(false), 2000)
    } catch (err: any) {
      setError(err?.message ?? 'Could not save.')
      // Put the toggle back: showing it as on when the server rejected it is
      // the one outcome that would actively mislead.
      api.notifyPrefs().then((p) => setSelected(p.digests ?? [])).catch(() => {})
    } finally {
      setBusy(false)
    }
  }

  const toggle = (id: string) =>
    save(selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id])

  return (
    <Card
      title="Scheduled digests"
      subtitle={`Batched summaries, sent in your timezone (${timezone})`}
      right={
        saved ? (
          <span className="text-[11px] text-bull">saved</span>
        ) : busy ? (
          <span className="text-[11px] text-slate-500">saving…</span>
        ) : null
      }
    >
      <div className="space-y-2">
        {SLOTS.map((slot) => {
          const on = selected.includes(slot.id)
          return (
            <label
              key={slot.id}
              className="flex cursor-pointer items-center gap-3 rounded border border-edge bg-ink-900 px-3 py-2 transition hover:border-slate-600"
            >
              <input
                type="checkbox"
                checked={on}
                disabled={busy}
                onChange={() => toggle(slot.id)}
                className="h-3.5 w-3.5 accent-accent"
              />
              <div className="flex-1">
                <div className="text-xs text-slate-200">
                  {slot.label}
                  <span className="tabular ml-2 text-slate-500">{slot.at}</span>
                </div>
                <div className="text-[11px] text-slate-600">{slot.why}</div>
              </div>
            </label>
          )
        })}
      </div>

      {error && <p className="mt-3 text-xs text-bear">{error}</p>}

      <p className="mt-3 border-t border-edge pt-2 text-[11px] text-slate-600">
        Alerts held back by quiet hours or the hourly cap are collected into the next digest
        rather than dropped.
      </p>
    </Card>
  )
}
