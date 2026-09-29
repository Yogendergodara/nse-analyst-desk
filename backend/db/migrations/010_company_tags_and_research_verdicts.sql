-- Company industry tags and stored research verdicts (NEXT_FIXES P-9). Idempotent.
--
-- company_tags: an LLM reads each company's own business description once and tags its
-- industries; a tag is kept only with a verbatim quote from that disclosure. Stored so a
-- query is a lookup, and reviewable.
--
-- research_verdicts: every approve / flag / reject the research stage produces, with the
-- algorithm's rank at the time. The point is to measure, later, whether research improves
-- the picks (rejected vs approved forward returns) instead of assuming it.

CREATE TABLE IF NOT EXISTS company_tags (
  symbol    TEXT PRIMARY KEY,
  tags      JSONB       NOT NULL DEFAULT '[]',
  quote     TEXT        NOT NULL,
  source    TEXT        NOT NULL DEFAULT 'business_summary',
  tagged_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS research_verdicts (
  id             UUID PRIMARY KEY,
  request_id     TEXT        NOT NULL,
  symbol         TEXT        NOT NULL,
  algo_rank      INT         NOT NULL,
  probability    NUMERIC,
  action         TEXT,
  verdict        TEXT        NOT NULL,
  summary        TEXT,
  concerns       JSONB       NOT NULL DEFAULT '[]',
  uncited        JSONB       NOT NULL DEFAULT '[]',
  model          TEXT,
  prompt_version TEXT,
  reading        TEXT,
  reading_text   TEXT,
  decided_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
  cached         BOOL        NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_research_verdicts_symbol ON research_verdicts (symbol, decided_at);

INSERT INTO schema_migrations (version, applied_at)
VALUES ('010_company_tags_and_research_verdicts', now())
ON CONFLICT (version) DO NOTHING;
