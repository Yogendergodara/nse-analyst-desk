-- What ordered the list, stored with each research verdict (Stage 6 / H19). Idempotent.
--
-- The IC of a scoring profile is the rank correlation between the score a name was ordered by and
-- the return that followed. research_verdicts kept the algorithm's rank but not the profile or its
-- score, so a matured outcome could not be joined to the number that ranked it.
--
-- profile_id    the profile whose score ordered the list; NULL under the default ranker order.
-- profile_score the row's UNROUNDED profile score (float64, QUERY_ROUTING 5b rule 11); NULL when
--               no profile ordered the list. NULL is "not scored", never 0.
--
-- Rows written before this migration have NULL in both and are not counted as scores.

ALTER TABLE research_verdicts ADD COLUMN IF NOT EXISTS profile_id TEXT;
ALTER TABLE research_verdicts ADD COLUMN IF NOT EXISTS profile_score DOUBLE PRECISION;

CREATE INDEX IF NOT EXISTS idx_research_verdicts_profile
  ON research_verdicts (profile_id, decided_at) WHERE profile_id IS NOT NULL;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('012_research_verdict_profile_score', now())
ON CONFLICT (version) DO NOTHING;
