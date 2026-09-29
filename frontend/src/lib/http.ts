/**
 * The fetch wrapper every call goes through.
 *
 * Three jobs the previous one did not do:
 *
 * **Attach the token.** Nothing sent an `Authorization` header, so every
 * guarded route answered 401 and the UI reported it as a generic failure.
 *
 * **Refresh once, not in a loop.** A 401 triggers exactly one refresh attempt,
 * shared across concurrent requests. Without the sharing, five panels loading
 * at once fire five refreshes and four of them are rejected as token reuse —
 * which the backend correctly treats as theft and revokes the whole family.
 *
 * **Read the real error envelope.** The backend returns
 * `{error: {code, message, correlation_id}}`, not `{detail}`. The old client
 * read `detail`, so every backend error surfaced as "request failed: 400" with
 * the actual reason discarded.
 */
import { tokens, useAuth } from './auth'

export class ApiError extends Error {
  code: string
  status: number
  correlationId: string | null
  retryAfter: number | null

  constructor(
    message: string,
    status: number,
    code = 'error',
    correlationId: string | null = null,
    retryAfter: number | null = null,
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.correlationId = correlationId
    this.retryAfter = retryAfter
  }
}

async function toError(res: Response): Promise<ApiError> {
  const retryAfter = res.headers.get('Retry-After')
  let body: any = null
  try {
    body = await res.json()
  } catch {
    /* a non-JSON body is possible on a gateway error */
  }

  const envelope = body?.error
  const message =
    envelope?.message ||
    body?.detail ||
    (res.status === 401
      ? 'Your session has expired. Please sign in again.'
      : res.status === 403
        ? 'You do not have permission to do that.'
        : `Request failed (${res.status})`)

  return new ApiError(
    message,
    res.status,
    envelope?.code || String(res.status),
    envelope?.correlation_id ?? null,
    retryAfter ? Number(retryAfter) : null,
  )
}

/** One refresh in flight at a time, awaited by everyone who needs it. */
let refreshing: Promise<boolean> | null = null

async function refreshSession(): Promise<boolean> {
  const refresh_token = tokens.refresh()
  if (!refresh_token) return false

  try {
    const res = await fetch('/api/auth/refresh', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ refresh_token }),
    })
    if (!res.ok) return false

    const data = await res.json()
    useAuth.getState().setSession(data)
    return true
  } catch {
    return false
  }
}

function sharedRefresh(): Promise<boolean> {
  if (!refreshing) {
    refreshing = refreshSession().finally(() => {
      refreshing = null
    })
  }
  return refreshing
}

interface Options extends RequestInit {
  /** Set for the auth endpoints themselves, which must not attach a token. */
  anonymous?: boolean
  /** Internal: prevents a refreshed request from refreshing again. */
  retried?: boolean
}

export async function request<T>(path: string, options: Options = {}): Promise<T> {
  const { anonymous, retried, headers, ...init } = options

  const token = anonymous ? null : tokens.access()
  const res = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(headers || {}),
    },
  })

  if (res.status === 401 && !anonymous && !retried) {
    if (await sharedRefresh()) {
      return request<T>(path, { ...options, retried: true })
    }
    // The refresh failed, so the session is genuinely over. Expiring here is
    // what sends the app back to the login screen - with the reason.
    useAuth.getState().expire()
    throw await toError(res)
  }

  if (!res.ok) throw await toError(res)
  if (res.status === 204) return undefined as T

  return res.json()
}

/**
 * A key for mutations that must not double-apply.
 *
 * The backend supports `Idempotency-Key` on POST/PATCH/DELETE: a retried
 * request replays the first response instead of creating a second position.
 * Without it, a user who taps "add" twice on a slow connection ends up holding
 * double the size they intended.
 */
export function idempotencyKey(): string {
  return crypto.randomUUID()
}
