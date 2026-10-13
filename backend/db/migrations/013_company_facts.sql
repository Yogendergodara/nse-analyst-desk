-- Facts a company's own disclosure states (NEXT_FIXES P-10, H14). Idempotent.
--
-- founded_year: read by code from the business summary's "<Name> was founded in YYYY" sentence;
-- the sentence is kept as the quote. ownership: 'psu' or 'mnc', kept only with a verbatim quote
-- that holds an evidence phrase. NULL means "the disclosure does not say", never "no".
-- A separate table, not columns on company_tags: a company can have facts and no industry tag.

CREATE TABLE IF NOT EXISTS company_facts (
  symbol             TEXT PRIMARY KEY,
  founded_year       INT,
  founded_year_quote TEXT,
  ownership          TEXT,
  ownership_parent   TEXT,
  ownership_parent_country TEXT,
  ownership_quote    TEXT,
  source             TEXT        NOT NULL DEFAULT 'business_summary',
  extracted_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO schema_migrations (version, applied_at)
VALUES ('013_company_facts', now())
ON CONFLICT (version) DO NOTHING;
