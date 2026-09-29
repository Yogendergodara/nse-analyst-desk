-- Model inputs recorded with each recommendation (GAPS C7). Idempotent.
--
-- The ranking model is trained on (features at decision time -> outcome). Nothing
-- ever recorded the features, so the trainer had no real input and no model could
-- be produced by the product. `recommendations` rows are immutable (a trigger
-- refuses UPDATE/DELETE); this is written once, at insert.

ALTER TABLE recommendations ADD COLUMN IF NOT EXISTS features JSONB;

INSERT INTO schema_migrations (version, applied_at)
VALUES ('009_recommendation_features', now())
ON CONFLICT (version) DO NOTHING;
