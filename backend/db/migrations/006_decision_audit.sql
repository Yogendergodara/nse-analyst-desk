-- Decision audit trail: what each analyst saw and which prompt it ran under
-- (GAPS AG-2, AG-3, AG-6). Idempotent: safe to re-run.
--
-- `agent_outputs` existed since 001 and nothing ever wrote to it, so no decision
-- was stored and none could be replayed. It already has `evidence` (JSONB, the
-- pack the analyst saw), `payload` (the verdict) and `payload_schema_version`.
-- What replay additionally needs is the content hash of that evidence and the
-- identity of the prompt, so a changed decision can be attributed to changed
-- data, a changed prompt, or neither.

ALTER TABLE agent_outputs ADD COLUMN IF NOT EXISTS evidence_hash    TEXT;
ALTER TABLE agent_outputs ADD COLUMN IF NOT EXISTS prompt_version   TEXT;
ALTER TABLE agent_outputs ADD COLUMN IF NOT EXISTS prompt_checksum  TEXT;

CREATE INDEX IF NOT EXISTS idx_agent_outputs_symbol ON agent_outputs (symbol, run_id);

INSERT INTO schema_migrations (version, applied_at)
VALUES ('006_decision_audit', now())
ON CONFLICT (version) DO NOTHING;
