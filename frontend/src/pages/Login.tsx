import { useState, type FormEvent } from 'react'
import { api, ApiError } from '../lib/api'
import { useAuth } from '../lib/auth'

/**
 * Sign in, or create an account.
 *
 * The whole product sits behind this. It did not exist, so every guarded route
 * answered 401 and the UI had no way to say why.
 */
export default function Login() {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const { setSession, setUser, sessionExpired } = useAuth()

  async function submit(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError(null)
    setNotice(null)

    try {
      if (mode === 'register') {
        await api.register(email, password)
        setNotice('Account created. Signing you in…')
      }

      const session = await api.login(email, password)
      setSession(session)

      // Permissions decide what the shell renders, so they are fetched before
      // the app is shown rather than after it has drawn the wrong nav.
      const me = await api.me()
      setUser(me.user, me.permissions)
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.code === 'rate_limited'
            ? `Too many attempts. Try again in ${err.retryAfter ?? 60}s.`
            : err.message
          : 'Could not reach the server.'
      setError(message)
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-ink-900 px-5 text-slate-200">
      <div className="w-full max-w-sm">
        <div className="mb-8 text-center">
          <div className="text-2xl font-semibold tracking-tight text-white">AlphaDesk</div>
          <div className="mt-1 text-[10px] uppercase tracking-widest text-slate-500">
            NSE · advisory only
          </div>
        </div>

        <form
          onSubmit={submit}
          className="rounded-lg border border-edge bg-ink-800 p-6 shadow-lg"
        >
          <div className="mb-5 flex gap-1 rounded-md bg-ink-900 p-1">
            {(['login', 'register'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => {
                  setMode(m)
                  setError(null)
                }}
                className={`flex-1 rounded px-3 py-1.5 text-xs font-medium transition ${
                  mode === m ? 'bg-ink-600 text-white' : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {m === 'login' ? 'Sign in' : 'Create account'}
              </button>
            ))}
          </div>

          {sessionExpired && !error && (
            <div
              role="status"
              className="mb-4 rounded border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn"
            >
              Your session expired, so you were signed out. Sign in again to carry on.
            </div>
          )}

          <label className="mb-1 block text-xs text-slate-400">Email</label>
          <input
            type="email"
            required
            autoFocus
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mb-4 w-full rounded-md border border-edge bg-ink-900 px-3 py-2 text-sm outline-none focus:border-accent"
          />

          <label className="mb-1 block text-xs text-slate-400">Password</label>
          <input
            type="password"
            required
            autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded-md border border-edge bg-ink-900 px-3 py-2 text-sm outline-none focus:border-accent"
          />
          {mode === 'register' && (
            <p className="mt-1.5 text-[11px] text-slate-500">
              At least 12 characters, with upper and lower case, a digit and a symbol.
            </p>
          )}

          {error && (
            <div className="mt-4 rounded-md border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bear">
              {error}
            </div>
          )}
          {notice && (
            <div className="mt-4 rounded-md border border-edge bg-ink-700 px-3 py-2 text-xs text-slate-300">
              {notice}
            </div>
          )}

          <button
            type="submit"
            disabled={busy}
            className="mt-5 w-full rounded-md bg-accent/90 px-3 py-2 text-sm font-medium text-ink-900 transition hover:bg-accent disabled:opacity-50"
          >
            {busy ? 'working…' : mode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>

        <p className="mt-6 text-center text-[11px] leading-relaxed text-slate-600">
          Educational and research use only. Not investment advice. Not a SEBI-registered
          research analyst or investment adviser.
        </p>
      </div>
    </div>
  )
}
