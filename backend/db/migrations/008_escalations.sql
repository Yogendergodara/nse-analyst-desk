-- Undelivered CRITICAL alerts survive a restart (GAPS N-12). Idempotent.
--
-- EscalationLog held its records in a Python list, so a restart silently emptied
-- the outstanding-escalations list - an accountability record ("alerts nobody
-- received"), not working state. user_id is TEXT: system-wide alerts use 'system'.

CREATE TABLE IF NOT EXISTS escalations (
  notification_id TEXT PRIMARY KEY,
  user_id         TEXT        NOT NULL,
  severity        TEXT        NOT NULL,
  attempted       JSONB       NOT NULL DEFAULT '[]',
  at              TIMESTAMPTZ NOT NULL DEFAULT now(),
  acknowledged    BOOL        NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_escalations_outstanding ON escalations (at)
  WHERE NOT acknowledged;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('008_escalations', now())
ON CONFLICT (version) DO NOTHING;
