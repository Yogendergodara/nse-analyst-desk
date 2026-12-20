import { request, idempotencyKey } from './http'
import { tokens } from './auth'
import type { User } from './auth'

export type Action = 'BUY' | 'ACCUMULATE' | 'WATCH' | 'AVOID' | 'INSUFFICIENT_DATA'
export type VerdictType = 'ADD' | 'HOLD' | 'TRIM' | 'EXIT'

export interface Pattern {
  name: string
  direction: 'bullish' | 'bearish'
  confidence: number
  level: number | null
}

export interface Pick {
  symbol: string
  name: string
  sector: string
  rank: number
  action: Action
  conviction: number
  dispersion: number
  ml_probability: number
  entry_low: number
  entry_high: number
  stop_loss: number
  target1: number
  target2: number
  risk_reward: number
  suggested_qty: number
  horizon: string
  thesis: string
  invalidation: string
  patterns: Pattern[]
  agent_breakdown: Record<string, { score: number; weight: number; confidence: number }>
  veto_reason: string | null
  critic_concerns: string[]
  critic_penalty: number
  cost_adjusted_target_pct: number
  generated_by: 'llm' | 'algo'
  /** What the publication gate concluded, so a downgrade is never unexplained. */
  blocked_by: string | null
  action_definition: Record<string, string>
  market_note: string | null
  data_completeness: number
  /** Share of the book after HRP and volatility targeting. */
  portfolio_weight: number | null
}

/** A candidate the gate refused, with the reason. */
export interface Withheld {
  symbol: string
  action: string
  reason: string
  blocked_by: string
  conviction: number
}

export interface Allocation {
  method: string
  weights: Record<string, number>
  scaling: {
    gross_exposure: number
    realised_vol: number
    target_vol: number
    scale: number
    reason: string
  } | null
  rebalance: {
    turnover: number
    cost_pct: number
    expected_benefit_pct: number
    worth_doing: boolean
    reason: string
  } | null
  diagnostics: Record<string, number | string | boolean>
}

export interface CycleResult {
  run_id: string
  started_at: string
  finished_at: string
  regime: string | null
  universe_size: number
  screened: number
  ranked: number
  picks: Pick[]
  degraded: boolean
  degraded_reason: string | null
  stage_timings_ms: Record<string, number>
  agent_stats: Record<string, any>
  withheld: Withheld[]
  kill_switch: KillSwitch
  /** `{}` when fewer than two picks were published — hence Partial. */
  allocation: Partial<Allocation>
}

export interface KillSwitch {
  engaged: boolean
  reason: string | null
  engaged_at: string | null
  history: { at: string; event: string; reason?: string; by?: string }[]
}

export interface PositionHealth {
  position_id: string
  user_id: string | null
  symbol: string
  ltp: number
  qty: number
  avg_price: number
  invested: number
  current_value: number
  pnl_abs: number
  pnl_pct: number
  net_pnl_after_costs: number
  health_score: number
  verdict: VerdictType
  reason: string
  drivers: Record<string, number>
  days_held: number
  persistence: PersistenceView | null
}

/** Whether a fall is a dip or a decline. `null` means it was not measured. */
export interface PersistenceView {
  character: 'trending' | 'mean_reverting' | 'random_walk' | 'unknown'
  half_life: number | null
  broke_down: boolean
  bars_since_break: number | null
  recovered: boolean
  drawdown_from_baseline: number | null
  adjustment: 'softened' | 'escalated' | null
  note: string | null
}

/** A holding the scorer could not price. Still the user's position. */
export interface UnpricedPosition {
  position_id: string
  symbol: string
  qty: number
  avg_price: number
  reason: string
}

export interface PortfolioRisk {
  total_invested: number
  current_value: number
  pnl_abs: number
  pnl_pct: number
  // null means the backend could not compute it (insufficient overlapping
  // return history) - distinct from 0, which would mean "measured, riskless".
  var_95: number | null
  cvar_95: number | null
  beta: number | null
  max_drawdown: number | null
  concentration: Record<string, number>
  top_correlations: { a: string; b: string; correlation: number }[]
  warnings: string[]
}

export interface Notification {
  id: string
  user_id: string | null
  symbol: string | null
  trigger_type: string
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
  title: string
  body: string
  created_at: string
  read: boolean
}

/** One factor's Information Coefficient over the backtest window. */
export interface FactorIC {
  factor: string
  horizon_days: number
  n_periods: number
  mean_ic: number
  icir: number
  t_stat: number
  p_value: number
  hit_rate: number
  interpretable: boolean
  strength: string
  survives_fdr: boolean | null
  verdict: string
}

export interface FactorICReport {
  measured: boolean
  reason?: string
  horizon_days?: number
  fdr?: number
  factors?: Record<string, FactorIC>
  survivors?: string[]
  note?: string
}

/** One researched name in a filtered answer. */
export interface FilteredVerdict {
  verdict: 'approve' | 'flag' | 'reject' | 'unavailable'
  summary: string
  concerns: { claim: string; cites: string[]; about?: string | null }[]
  uncited: string[]
  /** Cited claims that disputed a fact the code verified (listing date, sector...): shown, never
   *  counted. */
  overruled?: { claim: string; cites: string[]; fact: string }[]
  /** Why a reject became a flag: "no valid citation" or "contradicts a verified fact". */
  downgrade_reason?: string | null
  cached: boolean
  model: string
}

export interface FilteredRow {
  rank: number
  algo_rank: number
  symbol: string
  name: string
  sector: string
  action: Action
  conviction: number
  reason: string
  probability: number
  levels: Record<string, number | null>
  flags: string[]
  /** The profile score the list was ordered by; null under the default ranker order. */
  profile_score: number | null
  profile_flag: string | null
  /** The profile score taken apart: per sleeve and per measure, weight x standardised value.
   *  Unrounded; they sum to the score. Empty under the ranker order. */
  contributions?: SleeveContribution[]
  /** Position in the profile order (of every scored name) and its 90% bootstrap range [best,
   *  worst]: how much the rank depends on which peers are in the set. Null when not measured. */
  profile_rank?: number | null
  rank_range?: [number, number] | null
  /** Who says this is a PSU / MNC, one claim per source. Null when no source states one. */
  ownership?: FilteredOwnership | null
  research: FilteredVerdict
}

export interface OwnershipClaim {
  source: 'dipam' | 'model'
  class: 'psu' | 'mnc' | null
  /** dipam: on the list or not, and the list's citation with its dates. */
  listed?: boolean
  citation?: string
  retrieved_on?: string
  category?: 'cpse' | 'pfi'
  /** model: the verbatim quote from the company's own description. */
  quote?: string | null
  parent?: string | null
  parent_country?: string | null
}

export interface FilteredOwnership {
  class: 'psu' | 'mnc'
  source: string | null
  claims: OwnershipClaim[]
}

export interface MeasureContribution {
  feature: string
  weight: number
  raw: number | null
  z: number
  contribution: number
}

export interface SleeveContribution {
  sleeve: string
  weight: number
  score: number
  contribution: number
  measures: MeasureContribution[]
}

/** POST /api/picks/filtered - every field the page reads. */
export interface FilteredResult {
  query: string
  request_id: string
  status: 'ok' | 'partial' | 'no_exact_match' | 'refused'
  label: string
  message: string
  read_as: {
    text: string
    query: string
    source: string
    filters: {
      sectors: string[]
      industries: string[]
      size: string | null
      horizon: string
      preset?: string | null
      tilts?: string[]
      ownership?: 'psu' | 'mnc' | null
    }
    ignored: ({ text: string; why: string } | string)[]
    sources: Record<string, string>
    corrections?: { from: string; to: string; why: string }[]
    /** Whether the AI reader read this query; a notice when keywords were used instead. */
    reader?: { model: 'used' | 'failed' | 'off'; notice: string | null; detail: string | null }
    constraints: string[]
  }
  rows: FilteredRow[]
  rejected: { symbol: string; algo_rank: number; name: string; reason: string }[]
  unrankable: { symbol?: string; reason?: string }[]
  /** Matched every other filter; a numeric filter could not be checked (value unknown). */
  unchecked?: { symbol: string; field: string; constraint: string; reason: string }[]
  /** Set when the list is empty because a filter's data is missing (e.g. DIPAM's PSU list):
   *  "cannot say", never "0 results". Show `reason` as given. */
  unavailable?: { filter: string | null; reason: string } | null
  /** Beginner only: names a deterministic safety check removed (`failed`) or could not run
   *  (`could_not_check`). Never in `rows`. Null for every other query. */
  left_out_for_safety?: {
    failed: number
    could_not_check: number
    by_rule: Record<string, number>
    names: { symbol: string; kind: 'failed' | 'could_not_check'; checks: string[]; reason: string }[]
  } | null
  closest: {
    emptied_by: string | null
    options: { dropped: string; label: string; count: number; symbols: string[] }[]
  }
  options?: { sectors: string[]; sizes: string[] }
  /** "default weights", "mid profile, tilted to growth, long horizon" ... */
  ranked_for?: string | null
  pipeline?: {
    order_by: 'ranker' | 'profile_score' | null
    gates: string[]
    unavailable: { id: string; why: string }[]
    conflicts: string[]
    refusal: string | null
    pipeline_hash: string
  } | null
  size_bands?: { label?: string } | string
  /** QUERY_ROUTING §10: how the answer was produced. */
  concepts_applied?: string[]
  concepts_ignored?: { text: string; why: string }[]
  concepts_unavailable?: { id: string; why: string }[]
  profile?: { id: string; weights: Record<string, number>; source: string } | null
  trace?: {
    plan_hash: string | null
    pipeline_hash: string | null
    gates: string[]
    steps: { step: string; in: number; out: number; note?: string; constraint?: string }[]
    dropped_features?: { feature: string; measured: number; of: number; note?: string }[]
    // A sleeve the design fills with several measures that rests on one after the coverage rule.
    thin_sleeves?: { sector: string; sleeve: string; rests_on: string; unmeasured: string[]; text: string }[]
    caveats?: { feature: string; text: string }[]
    /** The weights actually applied, after any multiplier (momentum volatility scaling). */
    sleeve_weights?: Record<string, number>
    /** H26: the momentum factor's volatility scaling; multiplier null when it could not be measured. */
    momentum_scaling?: {
      factor_days: number
      multiplier: number | null
      recent_vol?: number
      target_vol?: number
    } | null
    method?: string
    sector_neutral?: boolean
  }
  meta: {
    eligible: number
    researched: number
    passed: number
    rejected: number
    pending: number
    research_available: boolean | null
    target: number
  }
}

export interface FilteredCorrection {
  sector?: string
  size?: string
  drop?: string[]
}

/** What a themed query was understood to mean. */
export interface ThemeResolution {
  intent: {
    query: string
    sectors: string[]
    names: string[]
    name_labels: string[]
    ignored: { text: string; why: string }[]
    constraints: { field: string; operator: string; value: number | null; describe: string }[]
    unmatched_terms: string[]
    summary: string
  }
  symbols: string[]
  count: number
  rankable: boolean
  reason: string
  excluded_by: Record<string, number>
  /** Which measure `symbols` is sorted by. `null` when nothing ordered it. */
  ordered_by: string | null
}

export interface ThemedResult {
  query: string
  resolution: ThemeResolution
  ranked: boolean
  matches: {
    symbol: string
    name: string
    sector: string
    fundamentals?: Record<string, number>
  }[]
  cycle: CycleResult | null
}

export interface SearchMatch {
  symbol: string
  name: string
  sector: string
  score: number
  matched_on: string
}

export interface SearchResponse {
  query: string
  sector: string
  count: number
  results: SearchMatch[]
  sectors: { sector: string; count: number }[]
}

export interface RelatedStocks {
  symbol: string
  same_sector: { symbol: string; name: string }[]
  correlated: {
    symbol: string
    name: string
    correlation: number
    note: string
    concentration_risk: boolean
  }[]
  lead_lag: {
    symbol: string
    name: string
    direction: 'leads' | 'follows'
    lag_days: number
    correlation: number
  }[]
  note: string
}

export interface SystemStatus {
  market_status: string
  llm_enabled: boolean
  mode: string
  adapter: string
  universe_size: number
  last_run: string | null
  notifications: { total: number; unread: number; suppressed: number }
  disclaimer: string
  kill_switch?: KillSwitch
  websocket?: { connections: number; authenticated: number; latest_sequence: number }
  ingest_quality?: Record<string, number>
  ranker_model?: {
    available: boolean
    influencing: boolean
    stage: string
    weight: number
    features: number
  }
  digests?: { subscribers: number; fired: number; errors: number }
}

const json = (body: unknown) => JSON.stringify(body)

/** POST/PATCH/DELETE that must not double-apply on a retry. */
const mutate = (path: string, method: string, body?: unknown) =>
  request<any>(path, {
    method,
    ...(body === undefined ? {} : { body: json(body) }),
    headers: { 'Idempotency-Key': idempotencyKey() },
  })

export const api = {
  // ---------------------------------------------------------------- auth
  login: (email: string, password: string) =>
    request<{ access_token: string; refresh_token: string; user: User }>(
      '/api/auth/login',
      { method: 'POST', body: json({ email, password }), anonymous: true },
    ),
  register: (email: string, password: string) =>
    request<any>('/api/auth/register', {
      method: 'POST',
      body: json({ email, password }),
      anonymous: true,
    }),
  // The backend requires the refresh token so it can revoke that specific
  // session; sending no body at all (as this used to) is a 422, not a no-op -
  // the request itself was rejected before logout ever ran.
  logout: () =>
    request<any>('/api/auth/logout', {
      method: 'POST',
      body: json({ refresh_token: tokens.refresh() ?? '' }),
    }),
  me: () => request<{ user: User; permissions: string[] }>('/api/auth/me'),
  // `Pick` is an exported interface in this file, so it shadows TypeScript's
  // built-in utility type. Spelled out rather than aliased.
  updateProfile: (body: {
    capital?: number
    risk_profile?: string
    timezone?: string
  }) => request<any>('/api/auth/me', { method: 'PATCH', body: json(body) }),

  // ---------------------------------------------------------------- system
  status: () => request<SystemStatus>('/api/system/status'),
  metrics: () => request<any>('/api/system/metrics'),
  traces: (traceId?: string) =>
    request<any>(`/api/system/traces${traceId ? `?trace_id=${traceId}` : ''}`),
  killSwitch: () => request<KillSwitch>('/api/system/kill-switch'),
  engageKillSwitch: (reason: string) =>
    mutate('/api/system/kill-switch', 'POST', { reason }),
  clearKillSwitch: () => mutate('/api/system/kill-switch', 'DELETE'),

  // ---------------------------------------------------------------- analysis
  runCycle: () => request<CycleResult>('/api/analysis/run', { method: 'POST' }),
  filteredPicks: (query: string, correct?: FilteredCorrection) =>
    mutate('/api/picks/filtered', 'POST', correct ? { query, correct } : { query }) as Promise<FilteredResult>,
  filteredResult: (id: string) =>
    request<FilteredResult>(`/api/picks/filtered/${encodeURIComponent(id)}`),
  picks: () => request<CycleResult>('/api/picks/top10'),
  universe: (limit = 200) =>
    request<{ symbol: string; name: string; sector: string }[]>(
      `/api/universe?limit=${limit}`,
    ),
  search: (q: string, limit = 25, sector = 'all') =>
    request<SearchResponse>(
      `/api/search?q=${encodeURIComponent(q)}&limit=${limit}&sector=${encodeURIComponent(sector)}`,
    ),
  suggest: (q: string, limit = 8) =>
    request<string[]>(`/api/search/suggest?q=${encodeURIComponent(q)}&limit=${limit}`),
  related: (symbol: string, limit = 6) =>
    request<RelatedStocks>(`/api/stocks/${symbol}/related?limit=${limit}`),
  candles: (symbol: string, days = 260) =>
    request<any>(`/api/stocks/${symbol}/candles?days=${days}`),
  // Sub-daily bars - a daily candle only ever plots once that trading day
  // fully closes, so it never shows today's session in progress.
  intraday: (symbol: string, interval = '5m', days = 5) =>
    request<any>(`/api/stocks/${symbol}/intraday?interval=${interval}&days=${days}`),
  detail: (symbol: string) => request<any>(`/api/stocks/${symbol}/detail`),
  price: (symbol: string) => request<{ symbol: string; ltp: number }>(`/api/stocks/${symbol}/price`),

  // ---------------------------------------------------------------- portfolio
  portfolio: () =>
    request<{
      positions: PositionHealth[]
      unpriced: UnpricedPosition[]
      risk: PortfolioRisk
      counts: Record<string, number>
      rebalance?: any[]
    }>('/api/portfolio'),
  addPosition: (body: {
    symbol: string
    qty: number
    avg_price: number
    stop_loss?: number
    target?: number
  }) => mutate('/api/portfolio/positions', 'POST', body),
  deletePosition: (id: string) => mutate(`/api/portfolio/positions/${id}`, 'DELETE'),
  corporateAction: (body: {
    symbol: string
    action_type: string
    ratio_num?: number
    ratio_den?: number
  }) => mutate('/api/portfolio/corporate-action', 'POST', body),

  // ---------------------------------------------------------------- alerts
  notifications: () =>
    request<{
      items: Notification[]
      stats: any
      suppressed_recent: any[]
      dead_letter: any[]
    }>('/api/notifications'),
  markRead: (id: string) => mutate(`/api/notifications/${id}/read`, 'POST'),
  deliveries: (id: string) => request<any[]>(`/api/notifications/${id}/deliveries`),

  // ------------------------------------------------------ accuracy & learning
  accuracy: (window = 90) => request<any>(`/api/accuracy?window=${window}`),
  runScoring: () => mutate('/api/accuracy/score', 'POST'),
  backtest: (sessions = 150, hold = 10, step = 5) =>
    request<{ summary: any; trades: any[]; factor_ic: FactorICReport }>(
      `/api/backtest?sessions=${sessions}&hold=${hold}&step=${step}`,
      { method: 'POST' },
    ),

  // ---------------------------------------------------------------- mcp
  mcpServers: () => request<any>('/api/mcp/servers'),
  mcpPermissions: (agent: string) => request<any>(`/api/mcp/permissions/${agent}`),

  // ---------------------------------------------------------------- research
  research: (symbol: string) => request<any>(`/api/stocks/${symbol}/research`),
  runResearch: (symbol: string) => mutate(`/api/stocks/${symbol}/research`, 'POST'),

  // --------------------------------------------------- notification settings
  notifyPrefs: () => request<any>('/api/notifications/prefs'),
  notifyChannels: () => request<any>('/api/notifications/channels'),
  addChannel: (body: { channel: string; identifier: string; push_keys?: any }) =>
    mutate('/api/notifications/channels', 'POST', body),
  verifyChannel: (token: string) =>
    mutate('/api/notifications/channels/verify', 'POST', { token }),
  revokeChannel: (id: string) => mutate(`/api/notifications/channels/${id}`, 'DELETE'),
  setTriggerPref: (body: any) =>
    request<any>('/api/notifications/prefs/triggers', {
      method: 'PUT',
      body: json(body),
    }),
  setQuietHours: (body: any) =>
    request<any>('/api/notifications/prefs/quiet-hours', {
      method: 'PUT',
      body: json(body),
    }),
  notifyRules: () => request<any>('/api/notifications/rules'),
  addRule: (body: any) => mutate('/api/notifications/rules', 'POST', body),
  deleteRule: (id: string) => mutate(`/api/notifications/rules/${id}`, 'DELETE'),
  pushKey: () => request<{ public_key: string }>('/api/notifications/push/key'),
  pushSubscribe: (body: { endpoint: string; keys: any }) =>
    mutate('/api/notifications/push/subscribe', 'POST', body),
  notifyEscalations: () => request<any>('/api/notifications/escalations'),
  ackEscalation: (id: string) =>
    mutate(`/api/notifications/escalations/${id}/ack`, 'POST'),
}

export { ApiError } from './http'
