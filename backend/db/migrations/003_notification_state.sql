-- Notification state that outlives a restart (GAPS N-5, N-7, N-8).
-- Idempotent: safe to re-run.
--
-- The preference logic, channel verification, custom rules and digest slots
-- were all implemented and all held in process memory. A user configured their
-- alerts, the server restarted, and the configuration was gone — silently, and
-- in the direction that matters: a disabled trigger quietly re-enables itself,
-- and quiet hours stop applying.
--
-- `notification_prefs` from 001 is keyed (user_id, trigger_type, channel),
-- which is right for per-trigger settings and wrong for the per-user ones.
-- Quiet hours, timezone, rate cap and digest slots belong to the user, not to
-- one row per trigger per channel — storing them there means N copies that can
-- disagree. This adds a per-user table beside it rather than reshaping a table
-- that already has rows.

-- ==================================================== per-user preferences
CREATE TABLE IF NOT EXISTS user_notification_prefs (
  user_id           UUID PRIMARY KEY,
  timezone          TEXT        NOT NULL DEFAULT 'Asia/Kolkata',
  quiet_hours_start TIME,
  quiet_hours_end   TIME,
  max_per_hour      INT         NOT NULL DEFAULT 20,
  digests           TEXT[]      NOT NULL DEFAULT '{}',
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

DO $$ BEGIN
  ALTER TABLE user_notification_prefs
    ADD CONSTRAINT fk_user_prefs_user FOREIGN KEY (user_id)
    REFERENCES users (id) ON DELETE CASCADE;
EXCEPTION
  WHEN duplicate_object THEN NULL;
  WHEN undefined_table  THEN NULL;
END $$;

-- ==================================================== N-7 custom alert rules
CREATE TABLE IF NOT EXISTS alert_rules (
  id           UUID PRIMARY KEY,
  user_id      UUID        NOT NULL,
  symbol       TEXT        NOT NULL,
  rule_type    TEXT        NOT NULL,
  params       JSONB       NOT NULL DEFAULT '{}',
  enabled      BOOL        NOT NULL DEFAULT TRUE,
  last_fired   TIMESTAMPTZ,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_alert_rules_user   ON alert_rules (user_id);
-- Rule evaluation walks by symbol on every quote batch, not by user.
CREATE INDEX IF NOT EXISTS idx_alert_rules_symbol ON alert_rules (symbol)
  WHERE enabled;

DO $$ BEGIN
  ALTER TABLE alert_rules
    ADD CONSTRAINT fk_alert_rule_user FOREIGN KEY (user_id)
    REFERENCES users (id) ON DELETE CASCADE;
EXCEPTION
  WHEN duplicate_object THEN NULL;
  WHEN undefined_table  THEN NULL;
END $$;

-- ==================================================== channel identities
-- 001 created the table; these are the columns the verification flow needs and
-- the index the dispatcher looks a user up by.
ALTER TABLE channel_identities ADD COLUMN IF NOT EXISTS verification_token   TEXT;
ALTER TABLE channel_identities ADD COLUMN IF NOT EXISTS verification_expires TIMESTAMPTZ;
ALTER TABLE channel_identities ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT now();

CREATE INDEX IF NOT EXISTS idx_channel_identities_user ON channel_identities (user_id)
  WHERE revoked_at IS NULL;

-- A verification token must be single-use and unguessable; a unique index makes
-- the single-use property the database's job rather than the caller's.
CREATE UNIQUE INDEX IF NOT EXISTS idx_channel_identities_token
  ON channel_identities (verification_token)
  WHERE verification_token IS NOT NULL;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('003_notification_state', now())
ON CONFLICT (version) DO NOTHING;
