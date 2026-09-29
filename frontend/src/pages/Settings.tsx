import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import { Button, Card, Empty, Stat } from '../components/ui'
import { KillSwitchPanel } from '../components/KillSwitch'
import { DigestPicker } from '../components/DigestPicker'

const TRIGGERS = [
  { key: 'stop_hit', label: 'Stop-loss breached', severity: 'CRITICAL' },
  { key: 'target_hit', label: 'Target reached', severity: 'HIGH' },
  { key: 'verdict_change', label: 'Position verdict changed', severity: 'HIGH' },
  { key: 'thesis_break', label: 'Thesis invalidated', severity: 'HIGH' },
  { key: 'risk_breach', label: 'Portfolio risk breach', severity: 'CRITICAL' },
  { key: 'new_picks', label: 'New Top 10 published', severity: 'MEDIUM' },
  { key: 'regime_flip', label: 'Market regime flip', severity: 'MEDIUM' },
  { key: 'surveillance', label: 'ASM / GSM / circuit', severity: 'HIGH' },
]

const CHANNELS = ['in_app', 'web_push', 'email', 'telegram'] as const
const SEVERITIES = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL'] as const
const DIGESTS = [
  { key: 'pre_open', label: 'Pre-open brief', time: '08:45' },
  { key: 'mid_session', label: 'Mid-session pulse', time: '12:30' },
  { key: 'post_close', label: 'Post-close wrap', time: '16:15' },
]

export default function Settings() {
  const [prefs, setPrefs] = useState<any>(null)
  const [channels, setChannels] = useState<any[]>([])
  const [rules, setRules] = useState<any[]>([])
  const [escalations, setEscalations] = useState<any[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [newChannel, setNewChannel] = useState({ channel: 'email', identifier: '' })
  const [pendingToken, setPendingToken] = useState<string | null>(null)
  const [newRule, setNewRule] = useState({ symbol: '', rule_type: 'price_above', level: '' })
  const [error, setError] = useState<string | null>(null)

  const load = async () => {
    try {
      const [p, c, r, e] = await Promise.all([
        api.notifyPrefs(),
        api.notifyChannels(),
        api.notifyRules(),
        api.notifyEscalations(),
      ])
      setPrefs(p)
      setChannels(c.channels)
      setRules(r.rules)
      setEscalations(e.outstanding)
    } catch (err: any) {
      setError(err.message)
    }
  }

  useEffect(() => {
    load()
  }, [])

  const updateTrigger = async (trigger: string, patch: any) => {
    setBusy(trigger)
    try {
      setPrefs(await api.setTriggerPref({ trigger, ...patch }))
    } finally {
      setBusy(null)
    }
  }

  const addChannel = async () => {
    if (!newChannel.identifier) return
    setBusy('channel')
    try {
      const created = await api.addChannel(newChannel)
      setPendingToken(created.verification_token)
      setNewChannel({ ...newChannel, identifier: '' })
      await load()
    } finally {
      setBusy(null)
    }
  }

  const verify = async () => {
    if (!pendingToken) return
    await api.verifyChannel(pendingToken)
    setPendingToken(null)
    await load()
  }

  const enablePush = async () => {
    setBusy('push')
    try {
      const { public_key } = await api.pushKey()
      // Vite's dev server can serve a raw .ts module under /src/; a
      // production build only emits the compiled worker at /sw.js (see
      // vite.config.ts) - registering /src/sw.ts there 404s and push
      // silently never subscribes (GAPS F-4).
      const registration = await navigator.serviceWorker.register(
        import.meta.env.DEV ? '/src/sw.ts' : '/sw.js',
        { type: 'module' },
      )
      const permission = await Notification.requestPermission()
      if (permission !== 'granted') {
        setError('Browser notifications were blocked. Enable them in site settings.')
        return
      }
      const subscription = await registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: public_key,
      })
      const json = subscription.toJSON()
      await api.pushSubscribe({ endpoint: json.endpoint!, keys: json.keys as any })
      await load()
    } catch (err: any) {
      setError(`Push could not be enabled: ${err.message}`)
    } finally {
      setBusy(null)
    }
  }

  const addRule = async () => {
    if (!newRule.symbol || !newRule.level) return
    setBusy('rule')
    try {
      await api.addRule({
        symbol: newRule.symbol.toUpperCase(),
        rule_type: newRule.rule_type,
        params:
          newRule.rule_type === 'pct_move'
            ? { pct: Number(newRule.level) }
            : newRule.rule_type === 'volume_spike'
              ? { ratio: Number(newRule.level) }
              : { level: Number(newRule.level) },
      })
      setNewRule({ ...newRule, symbol: '', level: '' })
      await load()
    } finally {
      setBusy(null)
    }
  }

  if (!prefs) return <Card><Empty message={error ?? 'loading…'} /></Card>

  const available: string[] = prefs.available_channels ?? []

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-white">Settings</h1>
        <p className="text-xs text-slate-500">
          CRITICAL alerts ignore quiet hours and rate limits by design — a stop-loss breach
          is never held back.
        </p>
      </div>

      <KillSwitchPanel />
      <DigestPicker />

      {error && (
        <div className="rounded border border-bear/40 bg-bear/10 px-4 py-2 text-sm text-bear">
          {error}
        </div>
      )}

      {escalations.length > 0 && (
        <Card title="Undelivered critical alerts">
          <p className="mb-2 text-[11px] text-slate-500">
            These reached no channel at all. They are recorded rather than dropped.
          </p>
          <ul className="space-y-1 text-xs">
            {escalations.map((e) => (
              <li key={e.notification_id} className="flex items-center justify-between">
                <span className="text-bear">
                  {e.severity} · tried {e.attempted.join(', ') || 'no channels configured'}
                </span>
                <button
                  onClick={async () => {
                    await api.ackEscalation(e.notification_id)
                    load()
                  }}
                  className="text-[11px] text-slate-500 hover:text-slate-300"
                >
                  acknowledge
                </button>
              </li>
            ))}
          </ul>
        </Card>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <Card><Stat label="Verified channels" value={String(available.length)} /></Card>
        <Card><Stat label="Custom rules" value={String(rules.length)} /></Card>
        <Card>
          <Stat
            label="Timezone"
            value={prefs.timezone}
            sub={prefs.quiet_hours ? `quiet ${prefs.quiet_hours.start}–${prefs.quiet_hours.end}` : 'no quiet hours'}
          />
        </Card>
      </div>

      <Card title="Delivery channels">
        {channels.length === 0 ? (
          <Empty message="No channels yet. An address only receives alerts once you confirm it." />
        ) : (
          <ul className="mb-4 space-y-1.5 text-xs">
            {channels.map((c) => (
              <li key={c.id} className="flex items-center justify-between border-b border-edge/40 pb-1.5">
                <span className="text-slate-300">
                  <span className="text-slate-500">{c.channel}</span> · {c.identifier}
                </span>
                <span className="flex items-center gap-3">
                  <span
                    className={
                      c.status === 'verified'
                        ? 'text-bull'
                        : c.status === 'pending_verification'
                          ? 'text-warn'
                          : 'text-bear'
                    }
                  >
                    {c.status.replace(/_/g, ' ')}
                    {c.bounces > 0 && ` (${c.bounces} bounces)`}
                  </span>
                  <button
                    onClick={async () => {
                      await api.revokeChannel(c.id)
                      load()
                    }}
                    className="text-slate-600 hover:text-bear"
                  >
                    remove
                  </button>
                </span>
              </li>
            ))}
          </ul>
        )}

        {pendingToken && (
          <div className="mb-3 rounded border border-warn/40 bg-warn/10 px-3 py-2 text-xs">
            <span className="text-warn">
              Confirm the address to activate it. In production this arrives by email or
              Telegram; here it is shown directly.
            </span>
            <Button onClick={verify} variant="ghost">Confirm now</Button>
          </div>
        )}

        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600">
              Channel
            </label>
            <select
              value={newChannel.channel}
              onChange={(e) => setNewChannel({ ...newChannel, channel: e.target.value })}
              className="rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200"
            >
              <option value="email">Email</option>
              <option value="telegram">Telegram chat id</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600">
              Address
            </label>
            <input
              value={newChannel.identifier}
              onChange={(e) => setNewChannel({ ...newChannel, identifier: e.target.value })}
              placeholder="you@example.com"
              className="w-56 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200 placeholder:text-slate-600"
            />
          </div>
          <Button onClick={addChannel} busy={busy === 'channel'}>Add channel</Button>
          <Button onClick={enablePush} busy={busy === 'push'} variant="ghost">
            Enable browser push
          </Button>
        </div>
      </Card>

      <Card title="What to be told about">
        <table className="w-full text-sm">
          <thead className="text-[10px] uppercase tracking-wider text-slate-500">
            <tr className="border-b border-edge">
              <th className="pb-2 text-left font-medium">Trigger</th>
              <th className="pb-2 text-left font-medium">Enabled</th>
              <th className="pb-2 text-left font-medium">Minimum severity</th>
              <th className="pb-2 text-left font-medium">Channels</th>
            </tr>
          </thead>
          <tbody>
            {TRIGGERS.map((t) => {
              const pref = prefs.triggers?.[t.key] ?? {
                enabled: true,
                min_severity: 'MEDIUM',
                channels: ['in_app'],
              }
              return (
                <tr key={t.key} className="border-b border-edge/50 last:border-0">
                  <td className="py-2">
                    <div className="text-slate-200">{t.label}</div>
                    <div className="text-[10px] text-slate-600">{t.severity}</div>
                  </td>
                  <td className="py-2">
                    <input
                      type="checkbox"
                      checked={pref.enabled}
                      disabled={busy === t.key}
                      onChange={(e) => updateTrigger(t.key, { enabled: e.target.checked })}
                      className="accent-accent"
                    />
                  </td>
                  <td className="py-2">
                    <select
                      value={pref.min_severity}
                      onChange={(e) => updateTrigger(t.key, { min_severity: e.target.value })}
                      className="rounded border border-edge bg-ink-700 px-1.5 py-1 text-xs text-slate-300"
                    >
                      {SEVERITIES.map((s) => (
                        <option key={s} value={s}>{s}</option>
                      ))}
                    </select>
                  </td>
                  <td className="py-2">
                    <div className="flex flex-wrap gap-1.5">
                      {CHANNELS.map((ch) => {
                        const on = pref.channels?.includes(ch)
                        const usable = ch === 'in_app' || available.includes(ch)
                        return (
                          <button
                            key={ch}
                            disabled={!usable}
                            title={usable ? '' : 'add and confirm this channel first'}
                            onClick={() =>
                              updateTrigger(t.key, {
                                channels: on
                                  ? pref.channels.filter((c: string) => c !== ch)
                                  : [...(pref.channels ?? []), ch],
                              })
                            }
                            className={`rounded border px-1.5 py-0.5 text-[10px] transition ${
                              on
                                ? 'border-accent/40 bg-accent/15 text-accent'
                                : usable
                                  ? 'border-edge text-slate-500 hover:text-slate-300'
                                  : 'border-edge/40 text-slate-700'
                            }`}
                          >
                            {ch.replace('_', ' ')}
                          </button>
                        )
                      })}
                    </div>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Quiet hours and digests">
          <div className="mb-4 flex flex-wrap items-end gap-3">
            {[
              { key: 'quiet_start', label: 'Quiet from', value: prefs.quiet_hours?.start },
              { key: 'quiet_end', label: 'Quiet until', value: prefs.quiet_hours?.end },
            ].map((f) => (
              <div key={f.key}>
                <label className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600">
                  {f.label}
                </label>
                <input
                  defaultValue={(f.value ?? '').slice(0, 5)}
                  onBlur={(e) =>
                    api.setQuietHours({ [f.key]: e.target.value } as any).then(setPrefs)
                  }
                  placeholder="22:00"
                  className="w-24 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200"
                />
              </div>
            ))}
            <div>
              <label className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600">
                Timezone
              </label>
              <input
                defaultValue={prefs.timezone}
                onBlur={(e) => api.setQuietHours({ timezone: e.target.value }).then(setPrefs)}
                className="w-40 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200"
              />
            </div>
            <div>
              <label
                htmlFor="max-per-hour"
                className="mb-1 block text-[10px] uppercase tracking-wider text-slate-600"
              >
                Max alerts / hour
              </label>
              <input
                id="max-per-hour"
                type="number"
                min={1}
                max={200}
                defaultValue={prefs.max_per_hour}
                onBlur={(e) => {
                  const n = Number(e.target.value)
                  // The API accepts 1-200; anything else would be a 422, so refuse it here
                  // and show what is actually saved rather than pretending it took.
                  if (!Number.isInteger(n) || n < 1 || n > 200) {
                    e.target.value = String(prefs.max_per_hour)
                    return
                  }
                  api.setQuietHours({ max_per_hour: n } as any).then(setPrefs)
                }}
                className="w-24 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200"
              />
            </div>
          </div>

          <div className="space-y-1.5">
            {DIGESTS.map((d) => {
              const on = prefs.digests?.includes(d.key)
              return (
                <label key={d.key} className="flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={(e) => {
                      const next = e.target.checked
                        ? [...(prefs.digests ?? []), d.key]
                        : prefs.digests.filter((x: string) => x !== d.key)
                      api.setQuietHours({ digests: next }).then(setPrefs)
                    }}
                    className="accent-accent"
                  />
                  <span className="text-slate-300">{d.label}</span>
                  <span className="text-slate-600">{d.time}</span>
                </label>
              )
            })}
          </div>
          <p className="mt-3 text-[11px] text-slate-600">
            Throttled and quiet-hour alerts are collected into the next digest rather than
            discarded.
          </p>
        </Card>

        <Card title="Custom alerts">
          {rules.length === 0 ? (
            <Empty message="No custom rules yet." />
          ) : (
            <ul className="mb-4 space-y-1.5 text-xs">
              {rules.map((r) => (
                <li key={r.id} className="flex items-center justify-between border-b border-edge/40 pb-1.5">
                  <span className="text-slate-300">
                    <span className="text-white">{r.symbol}</span>{' '}
                    <span className="text-slate-500">{r.rule_type.replace(/_/g, ' ')}</span>{' '}
                    {Object.values(r.params).join(', ')}
                  </span>
                  <button
                    onClick={async () => {
                      await api.deleteRule(r.id)
                      load()
                    }}
                    className="text-slate-600 hover:text-bear"
                  >
                    remove
                  </button>
                </li>
              ))}
            </ul>
          )}

          <div className="flex flex-wrap items-end gap-2">
            <input
              value={newRule.symbol}
              onChange={(e) => setNewRule({ ...newRule, symbol: e.target.value })}
              placeholder="SYMBOL"
              className="w-28 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200 placeholder:text-slate-600"
            />
            <select
              value={newRule.rule_type}
              onChange={(e) => setNewRule({ ...newRule, rule_type: e.target.value })}
              className="rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-300"
            >
              <option value="price_above">Price above</option>
              <option value="price_below">Price below</option>
              <option value="pct_move">% move</option>
              <option value="volume_spike">Volume spike (x)</option>
            </select>
            <input
              value={newRule.level}
              onChange={(e) => setNewRule({ ...newRule, level: e.target.value })}
              placeholder="value"
              className="w-24 rounded border border-edge bg-ink-700 px-2 py-1.5 text-sm text-slate-200 placeholder:text-slate-600"
            />
            <Button onClick={addRule} busy={busy === 'rule'}>Add rule</Button>
          </div>
        </Card>
      </div>
    </div>
  )
}
