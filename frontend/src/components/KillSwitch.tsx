import { useEffect, useState } from 'react'
import { api, type KillSwitch as KillSwitchState } from '../lib/api'
import { useAuth } from '../lib/auth'
import { Button, Card } from './ui'

/**
 * The halt control.
 *
 * It existed as a module-level object and an admin-only endpoint with nothing
 * in the UI, which means that on the day you need it there is no way to press
 * it. Deliberately sticky: it stays engaged until a person clears it, because
 * the situations that warrant a halt are exactly the ones where a metric
 * ticking back over the line proves nothing.
 */
export function KillSwitchPanel() {
  const { user } = useAuth()
  const [state, setState] = useState<KillSwitchState | null>(null)
  const [reason, setReason] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [confirming, setConfirming] = useState(false)

  const isAdmin = user?.role === 'admin'

  const load = () => api.killSwitch().then(setState).catch(() => {})
  useEffect(() => {
    load()
  }, [])

  async function engage() {
    if (!reason.trim()) {
      setError('A halt needs a reason — it is a record someone will read afterwards.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      setState(await api.engageKillSwitch(reason.trim()))
      setReason('')
      setConfirming(false)
    } catch (err: any) {
      setError(err?.message ?? 'Could not engage the halt.')
    } finally {
      setBusy(false)
    }
  }

  async function clear() {
    setBusy(true)
    setError(null)
    try {
      setState(await api.clearKillSwitch())
    } catch (err: any) {
      setError(err?.message ?? 'Could not clear the halt.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Card
      title="Publication halt"
      subtitle="Stops every new recommendation. Existing positions are unaffected."
      right={
        <span
          className={`rounded border px-2 py-0.5 text-[11px] ${
            state?.engaged
              ? 'border-bear/40 bg-bear/15 text-bear'
              : 'border-edge text-slate-500'
          }`}
        >
          {state?.engaged ? 'HALTED' : 'running'}
        </span>
      }
    >
      {state?.engaged && (
        <div className="mb-4 rounded border border-bear/40 bg-bear/10 px-3 py-2 text-xs">
          <div className="text-bear">{state.reason}</div>
          {state.engaged_at && (
            <div className="mt-1 text-slate-500">
              since {new Date(state.engaged_at).toLocaleString()}
            </div>
          )}
        </div>
      )}

      {!isAdmin ? (
        <p className="text-xs text-slate-500">
          Only an administrator can halt or resume publication. You can see the current state
          here.
        </p>
      ) : state?.engaged ? (
        <div className="flex items-center gap-3">
          <Button onClick={clear} busy={busy} variant="ghost">
            Resume publication
          </Button>
          <span className="text-[11px] text-slate-500">
            Recommendations will be issued again from the next cycle.
          </span>
        </div>
      ) : (
        <div className="space-y-2">
          <input
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="Why are you halting? e.g. vendor feed is producing bad prints"
            className="w-full rounded-md border border-edge bg-ink-900 px-3 py-2 text-xs outline-none focus:border-accent"
          />
          {confirming ? (
            <div className="flex items-center gap-2">
              <button
                onClick={engage}
                disabled={busy}
                className="rounded-md bg-bear/90 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-bear disabled:opacity-50"
              >
                {busy ? 'halting…' : 'Confirm halt'}
              </button>
              <Button onClick={() => setConfirming(false)} variant="ghost">
                Cancel
              </Button>
            </div>
          ) : (
            <Button onClick={() => setConfirming(true)} variant="ghost">
              Halt publication
            </Button>
          )}
        </div>
      )}

      {error && <p className="mt-3 text-xs text-bear">{error}</p>}

      {(state?.history?.length ?? 0) > 0 && (
        <div className="mt-4 border-t border-edge pt-3">
          <div className="mb-1.5 text-[10px] uppercase text-slate-600">Recent</div>
          <ul className="space-y-1 text-[11px] text-slate-500">
            {state!.history.slice().reverse().map((h, i) => (
              <li key={i}>
                <span className="text-slate-600">
                  {new Date(h.at).toLocaleString()}
                </span>{' '}
                {h.event}
                {h.reason ? ` — ${h.reason}` : ''}
                {h.by ? ` by ${h.by}` : ''}
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  )
}
