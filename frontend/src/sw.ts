/// <reference lib="webworker" />
/**
 * Service worker for Web Push (GAPS N-4, F-4).
 *
 * The one thing that matters here: a CRITICAL alert must survive a closed tab.
 * That is the whole reason push exists rather than relying on the WebSocket —
 * a stop-loss breach at 14:50 is useless if the browser tab was closed at 14:30.
 */

declare const self: ServiceWorkerGlobalScope

/**
 * `renotify` and `actions` are part of the Notification API for service
 * workers, but TypeScript's lib.dom.d.ts declares only the page-context
 * `NotificationOptions`, which omits both.
 *
 * They are declared here rather than deleted, because both do real work:
 * `renotify` makes a repeated CRITICAL alert re-alert instead of silently
 * replacing the previous one — which is precisely the case where the user must
 * be told twice — and `actions` is what puts "Open position" in the tray.
 */
interface ServiceWorkerNotificationOptions extends NotificationOptions {
  renotify?: boolean
  actions?: { action: string; title: string; icon?: string }[]
  vibrate?: number | number[]
}

interface PushPayload {
  title: string
  body: string
  tag?: string
  data?: {
    symbol?: string | null
    severity?: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
    deep_link?: string
  }
}

self.addEventListener('install', () => {
  // Take over immediately: an old worker would keep serving stale handlers.
  self.skipWaiting()
})

self.addEventListener('activate', (event: ExtendableEvent) => {
  event.waitUntil(self.clients.claim())
})

self.addEventListener('push', (event: PushEvent) => {
  let payload: PushPayload
  try {
    payload = event.data?.json() ?? { title: 'AlphaDesk', body: 'New alert' }
  } catch {
    payload = { title: 'AlphaDesk', body: event.data?.text() ?? 'New alert' }
  }

  const severity = payload.data?.severity ?? 'MEDIUM'
  const critical = severity === 'CRITICAL'

  event.waitUntil(
    self.registration.showNotification(payload.title, {
      body: payload.body,
      // A tag collapses repeats of the same trigger on the same symbol, so a
      // flapping position cannot bury the notification tray.
      tag: payload.tag ?? 'alphadesk',
      renotify: critical,
      requireInteraction: critical, // a stop-loss must not auto-dismiss
      silent: severity === 'LOW',
      badge: '/badge.png',
      icon: '/icon-192.png',
      data: payload.data ?? {},
      actions: payload.data?.symbol
        ? [
            { action: 'open', title: 'Open position' },
            { action: 'dismiss', title: 'Dismiss' },
          ]
        : [],
    } as ServiceWorkerNotificationOptions),
  )
})

self.addEventListener('notificationclick', (event: NotificationEvent) => {
  event.notification.close()
  if (event.action === 'dismiss') return

  const link = (event.notification.data?.deep_link as string) ?? '/notifications'

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((clients) => {
      // Reuse an open tab rather than piling up new ones.
      for (const client of clients) {
        if ('focus' in client) {
          void client.navigate(link)
          return client.focus()
        }
      }
      return self.clients.openWindow(link)
    }),
  )
})

self.addEventListener('pushsubscriptionchange', (event: Event) => {
  // The push service rotated the endpoint. Re-register, or this browser goes
  // silently deaf — the failure mode that makes push untrustworthy.
  const extendable = event as ExtendableEvent
  extendable.waitUntil(
    self.registration.pushManager
      .subscribe({ userVisibleOnly: true })
      .then((subscription) =>
        fetch('/api/notifications/push/subscribe', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            endpoint: subscription.endpoint,
            keys: subscription.toJSON().keys,
          }),
        }),
      )
      .catch(() => {
        /* re-subscription is best effort; the user can re-enable in settings */
      }),
  )
})

export {}
