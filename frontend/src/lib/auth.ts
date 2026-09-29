/**
 * Session state.
 *
 * **Where the tokens live, and why they live there.**
 *
 * The access token stays in memory. It is short-lived and it is the credential
 * sent on every request, so keeping it out of storage removes the easiest thing
 * for an injected script to grab.
 *
 * The refresh token is persisted. The first version kept both in memory, which
 * is defensible on paper and unusable in practice: every page refresh signed the
 * user out, and people re-registered rather than log in again — which is a worse
 * security outcome than the one it was avoiding.
 *
 * The mitigation is rotation, which the backend already enforces: each refresh
 * issues a new token and invalidates the old one, and presenting a used token
 * revokes the whole family as suspected theft. So a stolen refresh token is
 * usable once and then burns the session it came from, loudly.
 *
 * `sessionStorage`, not `localStorage`: the session ends when the tab closes,
 * so a shared machine does not leave a live session behind.
 */
import { create } from 'zustand'

const REFRESH_KEY = 'alphadesk.refresh'

/** Storage can throw — private mode, blocked site data. Never let it break boot. */
function readStored(): string | null {
  try {
    return sessionStorage.getItem(REFRESH_KEY)
  } catch {
    return null
  }
}

function writeStored(token: string | null): void {
  try {
    if (token) sessionStorage.setItem(REFRESH_KEY, token)
    else sessionStorage.removeItem(REFRESH_KEY)
  } catch {
    /* the session simply will not survive a refresh; not worth failing over */
  }
}

export interface User {
  id: string
  email: string
  role: 'admin' | 'trader' | 'viewer'
  verified: boolean
  capital: number
  risk_profile: string
  timezone: string
}

interface AuthState {
  user: User | null
  permissions: string[]
  accessToken: string | null
  refreshToken: string | null
  loading: boolean
  error: string | null
  /** True when a signed-in session was ended by the server (refresh failed), as
   *  opposed to the user signing out. The login screen says which. */
  sessionExpired: boolean
  expire: () => void
  setSession: (tokens: { access_token: string; refresh_token?: string }) => void
  setUser: (user: User, permissions: string[]) => void
  clear: () => void
  setError: (error: string | null) => void
  setLoading: (loading: boolean) => void
}

export const useAuth = create<AuthState>((set) => ({
  user: null,
  permissions: [],
  accessToken: null,
  // Restored at boot so a refresh resumes the session rather than ending it.
  refreshToken: readStored(),
  // Start loading whenever there is a token to redeem, so the login screen does
  // not flash before the session comes back.
  loading: Boolean(readStored()),
  error: null,
  sessionExpired: false,

  setSession: (tokens) => {
    // Rotation means the old refresh token is already dead; keeping it would
    // guarantee a "token reuse" revocation on the next attempt.
    if (tokens.refresh_token) writeStored(tokens.refresh_token)
    set({
      accessToken: tokens.access_token,
      refreshToken: tokens.refresh_token ?? readStored(),
      error: null,
      sessionExpired: false,
    })
  },

  setUser: (user, permissions) => set({ user, permissions, loading: false }),

  clear: () => {
    writeStored(null)
    set({
      user: null,
      permissions: [],
      accessToken: null,
      refreshToken: null,
      loading: false,
      error: null,
      sessionExpired: false,      // an explicit sign-out is not an expiry
    })
  },

  // A session the user did not end. Same clean-up as `clear`, but remembered, so
  // the login screen can say why they are back there instead of leaving them to
  // wonder whether they were signed out by mistake.
  expire: () => {
    writeStored(null)
    set({
      user: null,
      permissions: [],
      accessToken: null,
      refreshToken: null,
      loading: false,
      error: null,
      sessionExpired: true,
    })
  },

  setError: (error) => set({ error }),
  setLoading: (loading) => set({ loading }),
}))

/** Read outside React — the fetch wrapper is not a component. */
export const tokens = {
  access: () => useAuth.getState().accessToken,
  refresh: () => useAuth.getState().refreshToken,
}

export function can(permission: string): boolean {
  const { permissions, user } = useAuth.getState()
  if (user?.role === 'admin') return true
  return permissions.includes(permission)
}

export function isAdmin(): boolean {
  return useAuth.getState().user?.role === 'admin'
}
