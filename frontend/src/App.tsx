import { useEffect, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { api, type SystemStatus } from './lib/api'
import { useAuth } from './lib/auth'
import { ErrorBoundary } from './components/ErrorBoundary'
import Dashboard from './pages/Dashboard'
import Picks from './pages/Picks'
import Portfolio from './pages/Portfolio'
import RiskCenter from './pages/RiskCenter'
import StockDetail from './pages/StockDetail'
import Notifications from './pages/Notifications'
import Accuracy from './pages/Accuracy'
import McpConsole from './pages/McpConsole'
import Settings from './pages/Settings'
import Login from './pages/Login'
import Research from './pages/Research'
import Search from './pages/Search'
import { SearchBar } from './components/SearchBar'

const NAV = [
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/picks', label: 'Top 10' },
  { to: '/search', label: 'Find' },
  { to: '/portfolio', label: 'Portfolio' },
  { to: '/risk', label: 'Risk' },
  { to: '/notifications', label: 'Alerts' },
  { to: '/accuracy', label: 'Accuracy' },
  { to: '/research', label: 'Research' },
  { to: '/mcp', label: 'MCP' },
  { to: '/settings', label: 'Settings' },
]

export default function App() {
  const { user, accessToken, refreshToken, loading, setUser, setLoading, clear } =
    useAuth()
  const expire = useAuth((s) => s.expire)
  const [status, setStatus] = useState<SystemStatus | null>(null)
  // Consecutive failed status polls, and the browser's own view of connectivity.
  const [pollFailures, setPollFailures] = useState(0)
  const [online, setOnline] = useState(navigator.onLine)
  const location = useLocation()

  // Resume the session on boot.
  //
  // The access token is memory-only, so a refresh always starts without one.
  // What survives is the refresh token, and `api.me()` failing with a 401 is
  // exactly what the http layer redeems it on — so the ordinary call is also
  // the restore path, and there is no second code path to keep in step.
  useEffect(() => {
    if (!accessToken && !refreshToken) {
      setLoading(false)
      return
    }
    api
      .me()
      .then((me) => setUser(me.user, me.permissions))
      .catch(() => expire())
  }, [accessToken, refreshToken])

  useEffect(() => {
    if (!user) return
    const load = () =>
      api
        .status()
        .then((s) => {
          setStatus(s)
          setPollFailures(0)
        })
        .catch(() => setPollFailures((n) => n + 1))
    load()
    const timer = setInterval(load, 15000)
    return () => clearInterval(timer)
  }, [user])

  useEffect(() => {
    const up = () => setOnline(true)
    const down = () => setOnline(false)
    window.addEventListener('online', up)
    window.addEventListener('offline', down)
    return () => {
      window.removeEventListener('online', up)
      window.removeEventListener('offline', down)
    }
  }, [])

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-ink-900 text-sm text-slate-500">
        loading…
      </div>
    )
  }

  if (!user) return <Login />

  const marketColour =
    status?.market_status === 'open'
      ? 'text-bull'
      : status?.market_status === 'pre_open'
        ? 'text-warn'
        : 'text-slate-500'

  const halted = status?.kill_switch?.engaged

  async function signOut() {
    try {
      await api.logout()
    } catch {
      /* the session is ending either way */
    }
    clear()
  }

  return (
    <div className="min-h-screen bg-ink-900 text-slate-200">
      {/* Stale data must say it is stale: a frozen screen looks exactly like a quiet market.
          Two failed polls (~30s) rather than one, so a single dropped request stays quiet. */}
      {(!online || pollFailures >= 2) && (
        <div
          role="alert"
          className="border-b border-warn/40 bg-warn/10 px-5 py-2 text-center text-xs text-warn"
        >
          {!online
            ? 'You are offline. What you see may be out of date.'
            : 'Cannot reach the AlphaDesk API. What you see may be out of date.'}
        </div>
      )}

      {/* A halt is the single most important thing on the page when it is on. */}
      {halted && (
        <div className="border-b border-bear/40 bg-bear/15 px-5 py-2 text-center text-xs text-bear">
          <strong>Publication halted.</strong>{' '}
          {status?.kill_switch?.reason ?? 'No new recommendations are being issued.'}
        </div>
      )}

      <header className="sticky top-0 z-20 border-b border-edge bg-ink-800/80 backdrop-blur">
        <div className="mx-auto flex max-w-[1500px] items-center gap-6 px-5 py-3">
          <div className="flex items-baseline gap-2">
            <span className="text-lg font-semibold tracking-tight text-white">AlphaDesk</span>
            <span className="text-[10px] uppercase tracking-widest text-slate-500">NSE</span>
          </div>

          <nav className="flex gap-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                className={({ isActive }) =>
                  `rounded-md px-3 py-1.5 text-sm transition ${
                    isActive
                      ? 'bg-ink-600 text-white'
                      : 'text-slate-400 hover:bg-ink-700 hover:text-slate-200'
                  }`
                }
              >
                {n.label}
                {n.to === '/notifications' && (status?.notifications?.unread ?? 0) > 0 && (
                  <span className="ml-1.5 rounded-full bg-bear px-1.5 text-[10px] text-white">
                    {status!.notifications.unread}
                  </span>
                )}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-4 text-xs">
            {/* Reachable from every page: the Top 10 is what the desk chose,
                and this is how you look at anything else. */}
            <SearchBar />
            <span className={marketColour}>● market {status?.market_status ?? '—'}</span>
            <span
              className="rounded border border-edge px-2 py-0.5 text-slate-400"
              title={
                status?.llm_enabled
                  ? 'Analyst agents active'
                  : 'No API key: deterministic engine only. Rankings, levels and risk are unaffected.'
              }
            >
              {status?.mode ?? '—'}
            </span>
            <div className="flex items-center gap-2 border-l border-edge pl-4">
              <span className="text-slate-400" title={user.email}>
                {user.email.split('@')[0]}
                {user.role === 'admin' && (
                  <span className="ml-1.5 rounded bg-ink-600 px-1.5 py-0.5 text-[10px] text-accent">
                    admin
                  </span>
                )}
              </span>
              <button
                onClick={signOut}
                className="text-slate-500 transition hover:text-slate-300"
              >
                sign out
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1500px] px-5 py-6">
        {/* Keyed on the path: a crash on one page must not follow you to the
            next one you click - remounting the boundary on navigation clears
            its error state along with the broken tree. */}
        <ErrorBoundary key={location.pathname}>
          <Routes>
            <Route path="/" element={<Navigate to="/dashboard" replace />} />
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/picks" element={<Picks />} />
            <Route path="/search" element={<Search />} />
            <Route path="/portfolio" element={<Portfolio />} />
            <Route path="/risk" element={<RiskCenter />} />
            <Route path="/notifications" element={<Notifications />} />
            <Route path="/accuracy" element={<Accuracy />} />
            <Route path="/research" element={<Research />} />
            <Route path="/mcp" element={<McpConsole />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="/stock/:symbol" element={<StockDetail />} />
          </Routes>
        </ErrorBoundary>
      </main>

      <footer className="mx-auto max-w-[1500px] px-5 pb-8 pt-2 text-[11px] leading-relaxed text-slate-600">
        Educational and research use only. Not investment advice. Not a SEBI-registered research
        analyst or investment adviser. Past performance does not indicate future results.
      </footer>
    </div>
  )
}
