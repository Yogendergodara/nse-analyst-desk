-- AlphaDesk schema (spec section 5.2). Safe to re-run.
CREATE EXTENSION IF NOT EXISTS timescaledb;
CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================ market data
CREATE TABLE IF NOT EXISTS candles (
  symbol TEXT NOT NULL,
  tf     TEXT NOT NULL,
  ts     TIMESTAMPTZ NOT NULL,
  open NUMERIC, high NUMERIC, low NUMERIC, close NUMERIC,
  adj_close NUMERIC,                       -- DI-3: corporate-action adjusted
  volume BIGINT,
  source TEXT, ingested_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (symbol, tf, ts)
);
SELECT create_hypertable('candles', 'ts', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS indicators (
  symbol TEXT, tf TEXT, ts TIMESTAMPTZ,
  rsi14 NUMERIC, macd NUMERIC, macd_signal NUMERIC, macd_hist NUMERIC,
  ema20 NUMERIC, ema50 NUMERIC, ema200 NUMERIC,
  atr14 NUMERIC, adx14 NUMERIC, bb_upper NUMERIC, bb_lower NUMERIC,
  vwap NUMERIC, volume_ratio_20d NUMERIC, rel_strength NUMERIC, realised_vol NUMERIC,
  PRIMARY KEY (symbol, tf, ts)
);

-- ============================================================ NSE reference
CREATE TABLE IF NOT EXISTS trading_calendar (
  trade_date DATE PRIMARY KEY, is_open BOOL,
  session_start TIMESTAMPTZ, session_end TIMESTAMPTZ, note TEXT
);

CREATE TABLE IF NOT EXISTS scrip_master (
  symbol TEXT PRIMARY KEY, isin TEXT, name TEXT, series TEXT,
  lot_size INT, tick_size NUMERIC, sector TEXT, index_membership TEXT[],
  circuit_band NUMERIC, asm_stage TEXT, gsm_stage TEXT, fno_ban BOOL DEFAULT FALSE,
  avg_turnover_20d NUMERIC, impact_cost NUMERIC,
  status TEXT DEFAULT 'active',            -- active|suspended|delisted (DI-5)
  updated_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_scrip_isin ON scrip_master (isin);   -- DI-4

-- DI-2: point-in-time index membership kills survivorship bias in backtests
CREATE TABLE IF NOT EXISTS index_membership_history (
  symbol TEXT, index_name TEXT, from_date DATE, to_date DATE,
  PRIMARY KEY (symbol, index_name, from_date)
);

CREATE TABLE IF NOT EXISTS corporate_actions (
  id UUID PRIMARY KEY, symbol TEXT, ex_date DATE, action_type TEXT,
  ratio_num NUMERIC, ratio_den NUMERIC, amount NUMERIC,
  adjustment_factor NUMERIC, applied BOOL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS fundamentals (
  symbol TEXT, period DATE, as_of TIMESTAMPTZ,
  pe NUMERIC, pb NUMERIC, peg NUMERIC, ev_ebitda NUMERIC,
  roe NUMERIC, roce NUMERIC, debt_equity NUMERIC,
  rev_growth_yoy NUMERIC, profit_growth_yoy NUMERIC,
  promoter_pledge NUMERIC, sector TEXT, mcap NUMERIC,
  PRIMARY KEY (symbol, period)
);

CREATE TABLE IF NOT EXISTS news_items (
  id UUID PRIMARY KEY, symbol TEXT,
  published_at TIMESTAMPTZ,                -- DI-6: rank on this, never ingested_at
  ingested_at TIMESTAMPTZ DEFAULT now(),
  source TEXT, headline TEXT, url TEXT, body TEXT,
  sentiment NUMERIC, materiality SMALLINT, event_type TEXT,
  embedding VECTOR(1024), content_hash TEXT UNIQUE
);

-- ============================================================ agents & decisions
CREATE TABLE IF NOT EXISTS analysis_runs (
  run_id UUID PRIMARY KEY, started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ,
  universe TEXT, horizon TEXT, candidate_count INT, market_regime TEXT,
  status TEXT, degraded BOOL DEFAULT FALSE, degraded_reason TEXT,
  stage_timings JSONB, validator_rejection_rate NUMERIC, total_cost_usd NUMERIC
);

CREATE TABLE IF NOT EXISTS agent_outputs (
  id UUID PRIMARY KEY, run_id UUID REFERENCES analysis_runs, symbol TEXT,
  agent TEXT, score NUMERIC, confidence NUMERIC, stance TEXT, abstain BOOL,
  payload JSONB, evidence JSONB, rejected_claims JSONB,
  latency_ms INT, tokens INT, model TEXT, agent_version TEXT, source TEXT
);
CREATE INDEX IF NOT EXISTS idx_agent_outputs_run ON agent_outputs (run_id, symbol);

CREATE TABLE IF NOT EXISTS research_dossiers (
  id UUID PRIMARY KEY, symbol TEXT, version INT,
  generated_at TIMESTAMPTZ, expires_at TIMESTAMPTZ, trigger TEXT,
  business_model TEXT, revenue_mix JSONB, moat_rating SMALLINT,
  management_guidance TEXT, competitive_position TEXT, industry_outlook TEXT,
  bull_case JSONB, bear_case JSONB, red_flags JSONB, thesis TEXT,
  quality_score NUMERIC, tool_calls INT, tokens INT, cost_usd NUMERIC,
  UNIQUE (symbol, version)
);

CREATE TABLE IF NOT EXISTS dossier_citations (
  id UUID PRIMARY KEY, dossier_id UUID REFERENCES research_dossiers,
  claim_path TEXT, source_name TEXT, source_url TEXT, published_at DATE,
  source_tier SMALLINT, excerpt TEXT
);

CREATE TABLE IF NOT EXISTS recommendations (
  id UUID PRIMARY KEY, run_id UUID, symbol TEXT, rank INT, action TEXT,
  conviction NUMERIC, dispersion NUMERIC, ml_probability NUMERIC,
  entry_low NUMERIC, entry_high NUMERIC, stop_loss NUMERIC,
  target1 NUMERIC, target2 NUMERIC, risk_reward NUMERIC,
  horizon TEXT, suggested_qty INT, thesis TEXT, invalidation TEXT,
  agent_breakdown JSONB, veto_reason TEXT, generated_by TEXT,
  regime TEXT,                             -- slice key for learned weights (STAT-6)
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_reco_symbol ON recommendations (symbol, created_at DESC);

CREATE TABLE IF NOT EXISTS recommendation_outcomes (
  reco_id UUID REFERENCES recommendations, horizon_bucket TEXT,
  checked_at TIMESTAMPTZ, price NUMERIC, pct_return NUMERIC,
  benchmark_return NUMERIC,                -- STAT-5: alpha, not just "went up"
  r_multiple NUMERIC, cost_adjusted_return NUMERIC,   -- STAT-1
  hit_target BOOL, hit_stop BOOL, correct BOOL,
  PRIMARY KEY (reco_id, horizon_bucket)
);

CREATE TABLE IF NOT EXISTS agent_accuracy (
  agent TEXT, regime TEXT, sector TEXT, window_days INT,
  n INT, hit_rate NUMERIC, brier NUMERIC, avg_r NUMERIC,
  weight NUMERIC,                          -- shrunk toward prior (STAT-2/3)
  updated_at TIMESTAMPTZ DEFAULT now(),
  PRIMARY KEY (agent, regime, sector, window_days)
);

-- ============================================================ memory (spec 8)
CREATE TABLE IF NOT EXISTS agent_memories (
  id UUID PRIMARY KEY, scope TEXT, scope_key TEXT, agent TEXT, memory_type TEXT,
  content TEXT, embedding VECTOR(1024),
  confidence NUMERIC, evidence_count INT DEFAULT 1, supporting_run_ids UUID[],
  created_at TIMESTAMPTZ DEFAULT now(), last_confirmed_at TIMESTAMPTZ,
  expires_at TIMESTAMPTZ, superseded_by UUID
);
CREATE INDEX IF NOT EXISTS idx_memories_scope ON agent_memories (scope_key, agent)
  WHERE superseded_by IS NULL;

CREATE TABLE IF NOT EXISTS user_memories (
  id UUID PRIMARY KEY, user_id UUID, memory_type TEXT, content TEXT,
  confidence NUMERIC, source TEXT, created_at TIMESTAMPTZ DEFAULT now(),
  expires_at TIMESTAMPTZ
);

-- ============================================================ users & portfolio
CREATE TABLE IF NOT EXISTS users (
  id UUID PRIMARY KEY, email TEXT UNIQUE, role TEXT DEFAULT 'trader',
  risk_profile TEXT DEFAULT 'moderate', capital NUMERIC DEFAULT 1000000,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS positions (
  id UUID PRIMARY KEY, user_id UUID, symbol TEXT, isin TEXT,
  qty NUMERIC, avg_price NUMERIC, opened_at TIMESTAMPTZ,
  stop_loss NUMERIC, target NUMERIC, trailing_stop NUMERIC,
  source_reco_id UUID, paper BOOL DEFAULT FALSE, status TEXT DEFAULT 'open',
  last_ca_applied UUID                     -- DI-3 idempotency
);

CREATE TABLE IF NOT EXISTS position_health (
  position_id UUID, ts TIMESTAMPTZ,
  ltp NUMERIC, pnl_abs NUMERIC, pnl_pct NUMERIC, net_pnl_after_costs NUMERIC,
  health_score NUMERIC, verdict TEXT, reason TEXT, drivers JSONB,
  PRIMARY KEY (position_id, ts)
);

-- ============================================================ notifications
CREATE TABLE IF NOT EXISTS notifications (
  id UUID PRIMARY KEY, user_id UUID, symbol TEXT,
  trigger_type TEXT, severity TEXT, title TEXT, body TEXT, explanation TEXT,
  payload JSONB, deep_link TEXT,
  dedup_key TEXT NOT NULL, state_hash TEXT,
  created_at TIMESTAMPTZ DEFAULT now(), read_at TIMESTAMPTZ, snoozed_until TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_notif_unread ON notifications (user_id, created_at DESC)
  WHERE read_at IS NULL;

CREATE TABLE IF NOT EXISTS notification_deliveries (
  id UUID PRIMARY KEY, notification_id UUID REFERENCES notifications,
  channel TEXT, status TEXT, suppressed_reason TEXT,
  attempts INT DEFAULT 0, last_error TEXT,
  queued_at TIMESTAMPTZ, sent_at TIMESTAMPTZ, delivered_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS notification_prefs (
  user_id UUID, trigger_type TEXT, channel TEXT,
  enabled BOOL DEFAULT TRUE, min_severity TEXT DEFAULT 'MEDIUM',
  quiet_hours_start TIME, quiet_hours_end TIME,
  timezone TEXT DEFAULT 'Asia/Kolkata', max_per_hour INT DEFAULT 20,
  PRIMARY KEY (user_id, trigger_type, channel)
);

CREATE TABLE IF NOT EXISTS channel_identities (
  id UUID PRIMARY KEY, user_id UUID, channel TEXT, identifier TEXT,
  push_keys JSONB, verified_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS mcp_traces (
  id UUID PRIMARY KEY, run_id UUID, server TEXT, tool TEXT, args JSONB,
  latency_ms INT, cache_hit BOOL, error TEXT, ts TIMESTAMPTZ DEFAULT now()
);
