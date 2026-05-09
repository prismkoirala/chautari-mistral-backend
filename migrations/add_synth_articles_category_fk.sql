-- Migration: wire synth_articles.category to the categories table.
--
-- Ensures every synthesized article points at a real category slug and adds
-- a FK so future inserts with an unknown/empty slug fail fast instead of
-- writing NULL silently.
--
-- Run after create_synth_articles.sql in the Supabase SQL Editor.
-- Idempotent: safe to re-run.

-- ---------------------------------------------------------------------------
-- 1. Backfill NULL / empty categories to 'other'
-- ---------------------------------------------------------------------------
UPDATE public.synth_articles
SET    category = 'other'
WHERE  category IS NULL OR btrim(category) = '';

-- ---------------------------------------------------------------------------
-- 2. Repoint any rows whose slug is missing from `categories` to 'other'
--    (prevents FK creation from failing on orphan values).
-- ---------------------------------------------------------------------------
UPDATE public.synth_articles AS sa
SET    category = 'other'
WHERE  NOT EXISTS (
         SELECT 1 FROM public.categories c WHERE c.slug = sa.category
       );

-- ---------------------------------------------------------------------------
-- 3. Make `category` NOT NULL with a sensible default
-- ---------------------------------------------------------------------------
ALTER TABLE public.synth_articles
  ALTER COLUMN category SET DEFAULT 'other';

ALTER TABLE public.synth_articles
  ALTER COLUMN category SET NOT NULL;

-- ---------------------------------------------------------------------------
-- 4. Add FK synth_articles.category -> categories.slug
--    (categories.slug is UNIQUE, so this works.)
-- ---------------------------------------------------------------------------
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1
    FROM   information_schema.table_constraints
    WHERE  table_schema = 'public'
      AND  table_name   = 'synth_articles'
      AND  constraint_name = 'synth_articles_category_fkey'
  ) THEN
    ALTER TABLE public.synth_articles
      ADD CONSTRAINT synth_articles_category_fkey
      FOREIGN KEY (category)
      REFERENCES public.categories(slug)
      ON UPDATE CASCADE
      ON DELETE SET DEFAULT;
  END IF;
END $$;

-- Index to speed up category filtering (already created in the earlier
-- migration, but re-asserting with IF NOT EXISTS keeps this self-contained).
CREATE INDEX IF NOT EXISTS synth_articles_category_idx
  ON public.synth_articles (category);

COMMENT ON COLUMN public.synth_articles.category IS
  'Slug referencing public.categories(slug). Defaults to ''other''.';
