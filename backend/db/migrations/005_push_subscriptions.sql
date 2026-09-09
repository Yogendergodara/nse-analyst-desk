-- Web Push subscriptions that survive a restart (GAPS N-4, N-9).
-- Idempotent: safe to re-run.
--
-- `WebPushChannel.subscribe()` held every subscription in a plain Python dict
-- on the channel instance. A restart silently dropped every one of them, the
-- same class of bug 003 already fixed for preferences, identities and alert
-- rules — a user enables push, it works, the API restarts (a deploy, a crash,
-- a routine redeploy), and push alerts stop with no error anywhere: not to the
-- user, not in a log a human is likely to read.
--
-- One row per user, matching the channel's own single-subscription-per-user
-- behaviour today (multi-device push would need a composite key instead, and
-- is not implemented here — this migration is not the place to add it).

CREATE TABLE IF NOT EXISTS push_subscriptions (
  user_id    UUID PRIMARY KEY,
  endpoint   TEXT        NOT NULL,
  keys       JSONB       NOT NULL DEFAULT '{}',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

DO $$ BEGIN
  ALTER TABLE push_subscriptions
    ADD CONSTRAINT fk_push_subscriptions_user FOREIGN KEY (user_id)
    REFERENCES users (id) ON DELETE CASCADE;
EXCEPTION
  WHEN duplicate_object THEN NULL;
  WHEN undefined_table  THEN NULL;
END $$;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('005_push_subscriptions', now())
ON CONFLICT (version) DO NOTHING;
