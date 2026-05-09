-- Migration: store image source metadata for synthesized articles.
--
-- `image_url` (TEXT) keeps the direct image URL so existing frontend reads
-- continue to work. `image_meta` (JSONB) stores provider, source page URL,
-- title, attribution, and the search query that produced the hit. This
-- gives us proper source crediting on the article page.
--
-- Run after create_synth_articles.sql. Idempotent.

ALTER TABLE public.synth_articles
  ADD COLUMN IF NOT EXISTS image_meta JSONB DEFAULT NULL;

COMMENT ON COLUMN public.synth_articles.image_meta IS
  'Image provenance: { url, provider, source_url, title, attribution, query, fetched_at }';
