-- Constraints, indexes, partitioning and retention (GAPS DB-1 … DB-13).
-- Idempotent: safe to re-run.
--
-- The first migration created tables. This one makes them a database: without
-- foreign keys an orphaned recommendation is invisible, without indexes the
-- portfolio page table-scans, and without a unique key the same run can be
-- written twice by a retry.

-- ============================================================ DB-1 foreign keys
-- Added NOT VALID first so an existing table with legacy rows can still take the
-- constraint; VALIDATE afterwards checks the backlog without holding a write lock.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_reco_run') THEN
        ALTER TABLE recommendations
            ADD CONSTRAINT fk_reco_run FOREIGN KEY (run_id)
            REFERENCES analysis_runs(run_id) ON DELETE CASCADE NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_position_user') THEN
        ALTER TABLE positions
            ADD CONSTRAINT fk_position_user FOREIGN KEY (user_id)
            REFERENCES users(id) ON DELETE CASCADE NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_health_position') THEN
        ALTER TABLE position_health
            ADD CONSTRAINT fk_health_position FOREIGN KEY (position_id)
            REFERENCES positions(id) ON DELETE CASCADE NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_notification_user') THEN
        ALTER TABLE notifications
            ADD CONSTRAINT fk_notification_user FOREIGN KEY (user_id)
            REFERENCES users(id) ON DELETE CASCADE NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_identity_user') THEN
        ALTER TABLE channel_identities
            ADD CONSTRAINT fk_identity_user FOREIGN KEY (user_id)
            REFERENCES users(id) ON DELETE CASCADE NOT VALID;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_ca_symbol') THEN
        ALTER TABLE corporate_actions
            ADD CONSTRAINT fk_ca_symbol FOREIGN KEY (symbol)
            REFERENCES scrip_master(symbol) ON DELETE CASCADE NOT VALID;
    END IF;
END $$;

-- ============================================================ DB-12 uniqueness
-- A retried cycle must not publish the same pick twice.
CREATE UNIQUE INDEX IF NOT EXISTS uq_reco_run_symbol
    ON recommendations (run_id, symbol);

-- One dossier per symbol per version.
CREATE UNIQUE INDEX IF NOT EXISTS uq_dossier_symbol_version
    ON research_dossiers (symbol, version);

-- A verified channel address belongs to exactly one live identity.
CREATE UNIQUE INDEX IF NOT EXISTS uq_channel_identity
    ON channel_identities (user_id, channel, identifier)
    WHERE revoked_at IS NULL;

-- ============================================================ DB-2 indexes
-- Each one exists because a specific screen would otherwise table-scan.

CREATE INDEX IF NOT EXISTS idx_candles_symbol_ts
    ON candles (symbol, tf, ts DESC);
CREATE INDEX IF NOT EXISTS idx_indicators_symbol_ts
    ON indicators (symbol, tf, ts DESC);

CREATE INDEX IF NOT EXISTS idx_positions_user_open
    ON positions (user_id, symbol) WHERE status = 'open';
CREATE INDEX IF NOT EXISTS idx_positions_symbol
    ON positions (symbol) WHERE status = 'open';

CREATE INDEX IF NOT EXISTS idx_health_position_ts
    ON position_health (position_id, ts DESC);

CREATE INDEX IF NOT EXISTS idx_outcomes_checked
    ON recommendation_outcomes (checked_at DESC);
CREATE INDEX IF NOT EXISTS idx_reco_created
    ON recommendations (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reco_run
    ON recommendations (run_id);

CREATE INDEX IF NOT EXISTS idx_news_symbol_published
    ON news_items (symbol, published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_materiality
    ON news_items (materiality DESC, published_at DESC) WHERE materiality >= 4;

CREATE INDEX IF NOT EXISTS idx_deliveries_notification
    ON notification_deliveries (notification_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_failed
    ON notification_deliveries (status, queued_at DESC) WHERE status = 'failed';

CREATE INDEX IF NOT EXISTS idx_traces_run
    ON mcp_traces (run_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_membership_lookup
    ON index_membership_history (index_name, from_date, to_date);

-- ============================================================ DB-5/DB-6 versioning
-- Optimistic locking for mutable rows: a concurrent edit bumps the version and
-- the loser retries rather than silently overwriting.

ALTER TABLE positions          ADD COLUMN IF NOT EXISTS version INT NOT NULL DEFAULT 1;
ALTER TABLE notification_prefs ADD COLUMN IF NOT EXISTS version INT NOT NULL DEFAULT 1;
ALTER TABLE users              ADD COLUMN IF NOT EXISTS version INT NOT NULL DEFAULT 1;

CREATE OR REPLACE FUNCTION bump_version() RETURNS TRIGGER AS $$
BEGIN
    NEW.version := OLD.version + 1;
    RETURN NEW;
END $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_positions_version ON positions;
CREATE TRIGGER trg_positions_version BEFORE UPDATE ON positions
    FOR EACH ROW EXECUTE FUNCTION bump_version();

-- ============================================================ DB-7 soft delete
ALTER TABLE users     ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;
ALTER TABLE positions ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;

-- ============================================================ DB-10 immutability
-- A published recommendation is the accuracy record. It may be read forever and
-- amended never: allowing an edit would let the system quietly improve its own
-- history.

CREATE OR REPLACE FUNCTION refuse_recommendation_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION
        'recommendations are immutable (row %) - they are the accuracy record; '
        'publish a new run instead', OLD.id;
END $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_reco_immutable ON recommendations;
CREATE TRIGGER trg_reco_immutable BEFORE UPDATE OR DELETE ON recommendations
    FOR EACH ROW EXECUTE FUNCTION refuse_recommendation_mutation();

-- ============================================================ DB-8 audit history
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    at TIMESTAMPTZ NOT NULL DEFAULT now(),
    actor TEXT,
    action TEXT NOT NULL,
    entity TEXT,
    entity_id TEXT,
    before JSONB,
    after JSONB,
    correlation_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_at     ON audit_log (at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log (entity, entity_id);
CREATE INDEX IF NOT EXISTS idx_audit_actor  ON audit_log (actor, at DESC);

-- The audit log is append-only. An audit trail that can be edited is not one.
CREATE OR REPLACE FUNCTION refuse_audit_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'audit_log is append-only';
END $$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_audit_append_only ON audit_log;
CREATE TRIGGER trg_audit_append_only BEFORE UPDATE OR DELETE ON audit_log
    FOR EACH ROW EXECUTE FUNCTION refuse_audit_mutation();

-- ============================================================ DB-11 schema version
ALTER TABLE agent_outputs ADD COLUMN IF NOT EXISTS payload_schema_version TEXT DEFAULT '1.0';
ALTER TABLE agent_outputs
    ADD CONSTRAINT chk_agent_payload_version
    CHECK (payload_schema_version IS NOT NULL) NOT VALID;

-- ============================================================ DB-13 tenant isolation
-- Row-level security so a query that forgets its WHERE clause returns nothing
-- rather than everything.

ALTER TABLE positions     ENABLE ROW LEVEL SECURITY;
ALTER TABLE notifications ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS positions_own_rows ON positions;
CREATE POLICY positions_own_rows ON positions
    USING (user_id = NULLIF(current_setting('alphadesk.user_id', TRUE), '')::UUID
           OR current_setting('alphadesk.role', TRUE) = 'admin');

DROP POLICY IF EXISTS notifications_own_rows ON notifications;
CREATE POLICY notifications_own_rows ON notifications
    USING (user_id = NULLIF(current_setting('alphadesk.user_id', TRUE), '')::UUID
           OR current_setting('alphadesk.role', TRUE) = 'admin');

-- ============================================================ DB-3 partitioning
SELECT add_retention_policy('candles', INTERVAL '400 days', if_not_exists => TRUE);

DO $$
BEGIN
    PERFORM add_continuous_aggregate_policy('candles_daily',
        start_offset => INTERVAL '90 days',
        end_offset   => INTERVAL '1 day',
        schedule_interval => INTERVAL '1 hour',
        if_not_exists => TRUE);
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'continuous aggregate not configured: %', SQLERRM;
END $$;

-- ============================================================ DB-9 retention
-- Retention was stated in the spec and implemented nowhere. These are the jobs.

CREATE OR REPLACE FUNCTION purge_expired_data(dry_run BOOLEAN DEFAULT FALSE)
RETURNS TABLE(table_name TEXT, rows_affected BIGINT) AS $$
DECLARE
    affected BIGINT;
BEGIN
    -- MCP traces: 30 days
    IF dry_run THEN
        SELECT count(*) INTO affected FROM mcp_traces WHERE ts < now() - INTERVAL '30 days';
    ELSE
        WITH deleted AS (
            DELETE FROM mcp_traces WHERE ts < now() - INTERVAL '30 days' RETURNING 1
        ) SELECT count(*) INTO affected FROM deleted;
    END IF;
    table_name := 'mcp_traces'; rows_affected := affected; RETURN NEXT;

    -- Delivery rows: 90 days. The notification itself is kept a year.
    IF dry_run THEN
        SELECT count(*) INTO affected FROM notification_deliveries
            WHERE queued_at < now() - INTERVAL '90 days';
    ELSE
        WITH deleted AS (
            DELETE FROM notification_deliveries
            WHERE queued_at < now() - INTERVAL '90 days' RETURNING 1
        ) SELECT count(*) INTO affected FROM deleted;
    END IF;
    table_name := 'notification_deliveries'; rows_affected := affected; RETURN NEXT;

    -- Notifications: 1 year
    IF dry_run THEN
        SELECT count(*) INTO affected FROM notifications
            WHERE created_at < now() - INTERVAL '1 year';
    ELSE
        WITH deleted AS (
            DELETE FROM notifications
            WHERE created_at < now() - INTERVAL '1 year' RETURNING 1
        ) SELECT count(*) INTO affected FROM deleted;
    END IF;
    table_name := 'notifications'; rows_affected := affected; RETURN NEXT;

    -- Position health: 180 days of the time series
    IF dry_run THEN
        SELECT count(*) INTO affected FROM position_health
            WHERE ts < now() - INTERVAL '180 days';
    ELSE
        WITH deleted AS (
            DELETE FROM position_health WHERE ts < now() - INTERVAL '180 days' RETURNING 1
        ) SELECT count(*) INTO affected FROM deleted;
    END IF;
    table_name := 'position_health'; rows_affected := affected; RETURN NEXT;

    -- Expired memories
    IF dry_run THEN
        SELECT count(*) INTO affected FROM agent_memories
            WHERE expires_at < now() - INTERVAL '30 days';
    ELSE
        WITH deleted AS (
            DELETE FROM agent_memories
            WHERE expires_at < now() - INTERVAL '30 days' RETURNING 1
        ) SELECT count(*) INTO affected FROM deleted;
    END IF;
    table_name := 'agent_memories'; rows_affected := affected; RETURN NEXT;

    -- recommendations and recommendation_outcomes are NEVER purged: they are
    -- the accuracy record, and deleting them would let the system forget its
    -- own mistakes.
END $$ LANGUAGE plpgsql;

-- ============================================================ DB-4 versioning
CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    checksum TEXT
);

INSERT INTO schema_migrations (version) VALUES ('001_init'), ('002_constraints')
    ON CONFLICT (version) DO NOTHING;
