-- Migration: Create dedicated synth_articles table for AI-synthesized articles.
--
-- Goal: keep the original `articles` table reserved for RSS scraped news
-- (used for clustering / source material). All AI-generated output produced
-- by the Ollama synthesis pipeline lives in `synth_articles`.
--
-- Run this in the Supabase SQL Editor. The script is idempotent: it can be
-- re-run safely.

-- ---------------------------------------------------------------------------
-- 1. Create the synth_articles table
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.synth_articles (
  id              BIGSERIAL PRIMARY KEY,
  uid             TEXT UNIQUE NOT NULL,
  slug            TEXT UNIQUE NOT NULL,

  -- Editorial content
  title           TEXT NOT NULL,
  title_ne        TEXT DEFAULT '',
  url             TEXT DEFAULT '',
  excerpt         TEXT,
  summary_en      TEXT,
  summary_ne      TEXT,
  meta_desc       TEXT,
  meta_desc_ne    TEXT,
  tags            JSONB DEFAULT '[]'::jsonb,
  category        TEXT,

  -- Structured story content (array of content blocks)
  story_en        JSONB DEFAULT '[]'::jsonb,
  story_ne        JSONB DEFAULT '[]'::jsonb,

  -- Media / source metadata
  image_url       TEXT DEFAULT '',
  source          TEXT DEFAULT 'AI Synthesis',
  lang            TEXT DEFAULT 'en',

  -- Publishing timestamps
  published_at    TIMESTAMPTZ,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  modified_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),

  -- Engagement
  views_count     INTEGER DEFAULT 0,

  -- Synthesis-specific fields
  source_articles JSONB DEFAULT '[]'::jsonb,
  ai_model        TEXT,
  dedup_hash      TEXT,
  key_insights    JSONB DEFAULT '[]'::jsonb,
  why_it_matters  TEXT,
  internal_links  JSONB DEFAULT '[]'::jsonb,
  content_quality_score INTEGER
);

-- ---------------------------------------------------------------------------
-- 2. Indexes for common query patterns
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS synth_articles_created_at_idx
  ON public.synth_articles (created_at DESC);

CREATE INDEX IF NOT EXISTS synth_articles_published_at_idx
  ON public.synth_articles (published_at DESC);

CREATE INDEX IF NOT EXISTS synth_articles_category_idx
  ON public.synth_articles (category);

CREATE INDEX IF NOT EXISTS synth_articles_dedup_hash_idx
  ON public.synth_articles (dedup_hash);

CREATE INDEX IF NOT EXISTS synth_articles_slug_idx
  ON public.synth_articles (slug);

CREATE INDEX IF NOT EXISTS synth_articles_views_count_idx
  ON public.synth_articles (views_count DESC);

-- ---------------------------------------------------------------------------
-- 3. Backfill from existing articles table
-- ---------------------------------------------------------------------------
-- Copy any existing AI-synthesized rows from `articles` into the new table.
-- ON CONFLICT keeps the migration idempotent.
INSERT INTO public.synth_articles (
  uid, slug, title, title_ne, url, excerpt, summary_en, summary_ne,
  meta_desc, meta_desc_ne, tags, category, story_en, story_ne,
  image_url, source, lang, published_at, created_at, modified_at,
  views_count, source_articles, ai_model, dedup_hash, key_insights,
  why_it_matters, internal_links, content_quality_score
)
SELECT
  a.uid, a.slug, a.title, a.title_ne, a.url, a.excerpt, a.summary_en, a.summary_ne,
  a.meta_desc, a.meta_desc_ne, to_jsonb(a.tags), a.category, a.story_en, a.story_ne,
  a.image_url, a.source, a.lang, a.published_at,
  COALESCE(a.created_at, NOW()),
  COALESCE(a.created_at, NOW()),
  COALESCE(a.views_count, 0),
  COALESCE(a.source_articles, '[]'::jsonb),
  a.ai_model, a.dedup_hash,
  COALESCE(a.key_insights, '[]'::jsonb),
  a.why_it_matters,
  COALESCE(a.internal_links, '[]'::jsonb),
  a.content_quality_score
FROM public.articles AS a
WHERE a.is_ai_synthesized = TRUE
ON CONFLICT (uid) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 4. Remove migrated rows from articles (keep table for RSS only)
-- ---------------------------------------------------------------------------
DELETE FROM public.articles WHERE is_ai_synthesized = TRUE;

-- ---------------------------------------------------------------------------
-- 5. Comments for documentation
-- ---------------------------------------------------------------------------
COMMENT ON TABLE  public.synth_articles                  IS 'AI-synthesized articles produced by the Ollama synthesis pipeline.';
COMMENT ON COLUMN public.synth_articles.source_articles  IS 'Array of UIDs from public.articles used as source material';
COMMENT ON COLUMN public.synth_articles.ai_model         IS 'Model used for synthesis (e.g., ollama-mistral)';
COMMENT ON COLUMN public.synth_articles.dedup_hash       IS 'SHA256 hash used for plagiarism / duplicate detection';
COMMENT ON COLUMN public.synth_articles.key_insights     IS 'Structured key insights from synthesis';
COMMENT ON COLUMN public.synth_articles.why_it_matters   IS 'Why this news matters to Nepal';
COMMENT ON COLUMN public.synth_articles.internal_links   IS 'SEO internal links with anchor text';
COMMENT ON COLUMN public.synth_articles.content_quality_score IS 'SEO quality score 1-100';
