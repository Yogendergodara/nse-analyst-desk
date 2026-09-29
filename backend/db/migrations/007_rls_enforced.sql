-- Make the DB-13 row-level security real (GAPS DB-13). Idempotent.
--
-- 002 enabled RLS on positions and notifications. Two things kept it inert:
--   1. nothing set the `alphadesk.user_id` / `alphadesk.role` session variables the
--      policies read - now done per transaction by PostgresStore._scoped();
--   2. the application role owns these tables, and a table owner is exempt from
--      RLS unless the table is FORCEd.
-- (A third, not fixable here: a superuser or BYPASSRLS role skips RLS always. The
-- compose stack's POSTGRES_USER is a superuser - see PostgresStore.rls_enforced.)

-- Desk-wide notices (user_id IS NULL, e.g. a regime change) are meant for
-- everyone, as the application layer already treats them (GAPS 0b). The old
-- policy would have hidden every one of them from every user once forced.
-- Reads may see desk-wide rows; writes must be for oneself (or system/admin).
DROP POLICY IF EXISTS notifications_own_rows ON notifications;
CREATE POLICY notifications_own_rows ON notifications
    USING (user_id IS NULL
           OR user_id = NULLIF(current_setting('alphadesk.user_id', TRUE), '')::UUID
           OR current_setting('alphadesk.role', TRUE) = 'admin')
    WITH CHECK (user_id = NULLIF(current_setting('alphadesk.user_id', TRUE), '')::UUID
                OR current_setting('alphadesk.role', TRUE) = 'admin');

ALTER TABLE positions     FORCE ROW LEVEL SECURITY;
ALTER TABLE notifications FORCE ROW LEVEL SECURITY;

-- The retention function deletes notifications by age across all users. It is a
-- maintenance job, not a user request: run it in the admin context, or under a
-- forced, non-superuser role it would delete nothing and report success.
ALTER FUNCTION purge_expired_data(BOOLEAN) SET alphadesk.role = 'admin';

INSERT INTO schema_migrations (version, applied_at)
VALUES ('007_rls_enforced', now())
ON CONFLICT (version) DO NOTHING;
