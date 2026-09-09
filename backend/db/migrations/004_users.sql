-- User accounts that survive a restart (GAPS A-1).
-- Idempotent: safe to re-run.
--
-- `users` has existed since 001 and nothing ever wrote to it. Accounts lived in
-- a Python dict inside `AuthService`, which produced two failures that looked
-- unrelated:
--
--   * every restart wiped every account, so people re-registered constantly
--   * adding a position returned 500 with a ForeignKeyViolationError, because
--     `positions.user_id` references a `users` row that was never inserted
--
-- The second one stayed hidden until positions became owner-scoped. Before
-- that they carried no `user_id`, so the foreign key was never exercised.
--
-- The 001 table also lacks most of what an account actually is — there is no
-- password hash in it, so it could not have served as the source of truth even
-- if something had written to it.

ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash  TEXT;
ALTER TABLE users ADD COLUMN IF NOT EXISTS verified       BOOL NOT NULL DEFAULT FALSE;
ALTER TABLE users ADD COLUMN IF NOT EXISTS timezone       TEXT NOT NULL DEFAULT 'Asia/Kolkata';
ALTER TABLE users ADD COLUMN IF NOT EXISTS llm_budget_usd NUMERIC NOT NULL DEFAULT 10;
ALTER TABLE users ADD COLUMN IF NOT EXISTS llm_spent_usd  NUMERIC NOT NULL DEFAULT 0;

-- Lockout state belongs in the database, not in a process. Held in memory, a
-- restart clears the counter and hands an attacker a fresh set of attempts —
-- which is precisely the moment a lockout is supposed to be holding.
ALTER TABLE users ADD COLUMN IF NOT EXISTS failed_logins  INT NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN IF NOT EXISTS locked_until   TIMESTAMPTZ;

-- Soft delete: erasure keeps the row so the accuracy record stays attributable
-- while the personal data goes (L-6 / A-5).
ALTER TABLE users ADD COLUMN IF NOT EXISTS deleted_at     TIMESTAMPTZ;

-- Login looks up by email on every attempt, and the uniqueness is what stops
-- two accounts claiming one address.
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lower
  ON users (lower(email)) WHERE deleted_at IS NULL;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('004_users', now())
ON CONFLICT (version) DO NOTHING;
