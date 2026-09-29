-- The whole research verdict, stored (NEXT_FIXES G8). Idempotent.
--
-- research_verdicts kept the columns needed to MEASURE research (verdict, concerns, rank) but not the
-- documents the model was shown, so a verdict could not be served again after a restart with its
-- citations still resolving. `payload` holds the verdict as the API returns it (sources included);
-- the verdict cache is rebuilt from it at startup, so a repeat query costs no new model or search
-- calls. Rows written before this migration have NULL and are simply not rehydrated.

ALTER TABLE research_verdicts ADD COLUMN IF NOT EXISTS payload JSONB;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('011_research_verdict_payload', now())
ON CONFLICT (version) DO NOTHING;
