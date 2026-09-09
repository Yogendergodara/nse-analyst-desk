import { useEffect, useRef, useState } from 'react'
import { tokens } from './auth'

export interface QuoteTick {
  ltp: number
  change_pct: number
  ts: string
}

/**
 * The live stream.
 *
 * Rewritten for the authenticated protocol. The previous client sent
 * `{action: 'subscribe'}` and read `frame.channel`; the server now expects
 * `{type: 'auth'}` first and answers with typed, sequenced frames. Against the
 * current backend the old client connected, was closed for not authenticating,
 * and reported itself as merely disconnected.
 *
 * Three things it now does:
 *
 * **Authenticates.** A socket that never sends `auth` is closed inside the auth
 * window, and no data arrives at all.
 *
 * **Answers pings.** The server reaps connections that stop replying. Without a
 * pong the stream dies after the heartbeat timeout and looks like a network
 * fault.
 *
 * **Notices gaps.** Every frame carries a sequence number. A jump means frames
 * were dropped — worth knowing, because a quote stream that silently skips is
 * indistinguishable from a quiet market.
 */

type Frame = {
  type: string
  channel?: string
  seq?: number | null
  data?: any
  code?: string
  message?: string
  fatal?: boolean
  heartbeat_interval_seconds?: number
}

export type StreamState = 'connecting' | 'authenticating' | 'live' | 'closed' | 'unauthorised'

const RECONNECT_BASE_MS = 1000
const RECONNECT_MAX_MS = 30000

export function useStream(symbols: string[]) {
  const [quotes, setQuotes] = useState<Record<string, QuoteTick>>({})
  const [state, setState] = useState<StreamState>('connecting')
  const [progress, setProgress] = useState<Record<string, string>>({})
  const [alerts, setAlerts] = useState<any[]>([])
  const [gaps, setGaps] = useState(0)
  const [portfolioHealth, setPortfolioHealth] = useState<any[] | null>(null)

  const socket = useRef<WebSocket | null>(null)
  const subs = useRef<string[]>([])
  const lastSeq = useRef<number | null>(null)
  const attempt = useRef(0)
  const closed = useRef(false)

  useEffect(() => {
    closed.current = false

    const connect = () => {
      if (closed.current) return

      const token = tokens.access()
      if (!token) {
        // Not signed in yet. Wait rather than opening a socket that will only
        // be closed again — a reconnect loop against an auth failure is noise.
        setState('closed')
        return
      }

      const proto = location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${proto}://${location.host}/ws/stream`)
      socket.current = ws
      setState('connecting')

      ws.onopen = () => setState('authenticating')

      ws.onmessage = (event) => {
        let frame: Frame
        try {
          frame = JSON.parse(event.data)
        } catch {
          return
        }

        switch (frame.type) {
          case 'welcome':
            ws.send(JSON.stringify({ type: 'auth', token }))
            break

          case 'authenticated':
            attempt.current = 0
            setState('live')
            if (subs.current.length) {
              ws.send(JSON.stringify({ type: 'subscribe', symbols: subs.current }))
            }
            break

          case 'ping':
            ws.send(JSON.stringify({ type: 'pong' }))
            break

          case 'error':
            if (frame.code === 'unauthenticated' || frame.code === 'auth_timeout') {
              setState('unauthorised')
              closed.current = true // the token is the problem; retrying will not help
            }
            break

          case 'subscribed':
            break

          case 'event': {
            if (typeof frame.seq === 'number') {
              if (lastSeq.current !== null && frame.seq > lastSeq.current + 1) {
                setGaps((n) => n + 1)
              }
              lastSeq.current = frame.seq
            }

            if (frame.channel === 'quotes') {
              setQuotes((prev) => ({ ...prev, ...frame.data }))
            } else if (frame.channel === 'agent.progress') {
              setProgress((prev) => ({ ...prev, [frame.data.agent]: frame.data.status }))
            } else if (frame.channel === 'alerts') {
              setAlerts((prev) => [frame.data, ...prev].slice(0, 50))
            } else if (frame.channel === 'portfolio.health') {
              // Addressed to this user only (ws_endpoint.py Hub._deliver_to_user) —
              // pushed on the backend's health loop, not just on page load/poll.
              setPortfolioHealth(frame.data.positions)
            }
            break
          }
        }
      }

      ws.onclose = () => {
        if (closed.current) {
          setState((s) => (s === 'unauthorised' ? s : 'closed'))
          return
        }
        setState('closed')

        // Exponential backoff. A tight reconnect loop against a restarting
        // backend is a denial of service you inflict on yourself.
        const delay = Math.min(
          RECONNECT_BASE_MS * 2 ** attempt.current,
          RECONNECT_MAX_MS,
        )
        attempt.current += 1
        setTimeout(connect, delay)
      }
    }

    connect()

    return () => {
      closed.current = true
      socket.current?.close()
    }
  }, [])

  useEffect(() => {
    subs.current = symbols
    if (socket.current?.readyState === WebSocket.OPEN && symbols.length) {
      socket.current.send(JSON.stringify({ type: 'subscribe', symbols }))
    }
  }, [symbols.join(',')])

  return { quotes, state, connected: state === 'live', progress, alerts, gaps, portfolioHealth }
}
