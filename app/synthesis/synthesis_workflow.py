"""
Synthesis Workflow - Orchestrates AI article generation from RSS scrapes.

Workflow:
1. After RSS scrape completes, cluster articles by keyword (same event)
2. For each cluster with 5+ articles, call synthesizer
3. Enhance with SEO
4. Add internal links
5. Save to DB with is_ai_synthesized=true
"""

import asyncio
import hashlib
import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.database import get_client, upsert_category
from app.seo.dedup_engine import compute_dedup_hash, check_duplicate
from app.seo.article_enhancer import enhance_article
from app.seo.internal_linker import add_internal_links
from app.synthesis.article_synthesizer import ArticleSynthesizer, SynthesisResult
from app.synthesis.image_fetcher import fetch_image_for_article

logger = logging.getLogger(__name__)

# Minimum articles in a cluster to trigger synthesis
MIN_CLUSTER_SIZE = 5
# Maximum articles per cluster to synthesize
MAX_CLUSTER_SIZE = 10
# Target number of synthesized articles per run
TARGET_SYNTHESIZED_COUNT = 10
# Hours to look back for clustering
CLUSTER_LOOKBACK_HOURS = 24
# If a candidate cluster shares >= this fraction of its source UIDs with an
# already synthesized article, skip it (we've already covered that story).
CLUSTER_OVERLAP_SKIP_RATIO = 0.5


class ArticleCluster:
    """A cluster of related articles about the same event/topic."""
    
    def __init__(self, keyword: str):
        self.keyword = keyword
        self.articles: List[Dict[str, Any]] = []
        self.category: str = "other"
    
    def add_article(self, article: Dict[str, Any]):
        self.articles.append(article)
        # Use most common category
        if article.get("category") and article["category"] != "other":
            self.category = article["category"]
    
    @property
    def size(self) -> int:
        return len(self.articles)
    
    def to_synthesis_input(self) -> List[Dict[str, str]]:
        """Convert cluster to input format for synthesizer."""
        return [
            {
                "title": a["title"],
                "source": a["source"],
                "url": a.get("url", ""),
                "text": a.get("excerpt", "") or a.get("summary_en", "") or "",
            }
            for a in self.articles[:MAX_CLUSTER_SIZE]
        ]


class SynthesisWorkflow:
    """Orchestrates the AI article synthesis pipeline."""

    def __init__(self, ollama_model: str = "mistral"):
        self.ollama_model = ollama_model
        self.synthesizer = ArticleSynthesizer(model=ollama_model)
        self.logger = logging.getLogger(__name__)

    def _extract_cluster_keywords(self, article: Dict[str, Any]) -> List[str]:
        """Extract potential clustering keywords from article."""
        keywords = []
        
        # From tags
        if article.get("tags"):
            keywords.extend(article["tags"])
        
        # From title - extract key entities (capitalized phrases)
        import re
        title = article.get("title", "")
        # Find capitalized phrases (potential proper nouns)
        entities = re.findall(r'[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*', title)
        keywords.extend(entities)
        
        # From category
        if article.get("category") and article["category"] != "other":
            keywords.append(article["category"])
        
        # Clean and deduplicate
        cleaned = []
        seen = set()
        for kw in keywords:
            kw_clean = kw.lower().strip()
            if kw_clean and kw_clean not in seen and len(kw_clean) > 3:
                cleaned.append(kw_clean)
                seen.add(kw_clean)
        
        return cleaned

    def _cluster_articles(
        self,
        articles: List[Dict[str, Any]]
    ) -> List[ArticleCluster]:
        """
        Cluster articles by shared keywords/topics.
        
        Articles with overlapping keywords are grouped together.
        """
        clusters: Dict[str, ArticleCluster] = {}
        article_keywords: Dict[str, Set[str]] = {}
        
        # Build keyword index
        for article in articles:
            uid = article["uid"]
            keywords = set(self._extract_cluster_keywords(article))
            article_keywords[uid] = keywords
            
            # Find or create clusters for each keyword
            for kw in keywords:
                if kw not in clusters:
                    clusters[kw] = ArticleCluster(kw)
                clusters[kw].add_article(article)
        
        # Merge overlapping clusters
        merged_clusters = []
        processed = set()
        
        for kw, cluster in clusters.items():
            if kw in processed:
                continue
            
            # Find all clusters that share articles with this one
            uids_in_cluster = {a["uid"] for a in cluster.articles}
            related_clusters = [cluster]
            processed.add(kw)
            
            for other_kw, other_cluster in clusters.items():
                if other_kw in processed:
                    continue
                other_uids = {a["uid"] for a in other_cluster.articles}
                if uids_in_cluster & other_uids:  # Overlap
                    related_clusters.append(other_cluster)
                    processed.add(other_kw)
                    uids_in_cluster |= other_uids
            
            # Merge into one cluster
            merged = ArticleCluster(kw)
            seen_uids = set()
            for c in related_clusters:
                for a in c.articles:
                    if a["uid"] not in seen_uids:
                        merged.add_article(a)
                        seen_uids.add(a["uid"])
            
            if merged.size >= MIN_CLUSTER_SIZE:
                merged_clusters.append(merged)
        
        # Sort by size (largest first)
        merged_clusters.sort(key=lambda c: c.size, reverse=True)
        
        return merged_clusters

    def _fetch_used_source_uids(self, hours: int = CLUSTER_LOOKBACK_HOURS * 7) -> Set[str]:
        """Fetch UIDs of source articles already consumed by prior syntheses.

        Looks back further than the article window so repeatedly surfaced
        stories don't get re-synthesized.
        """
        used: Set[str] = set()
        self._prior_source_sets: List[Set[str]] = []
        try:
            client = get_client()
            since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
            resp = (
                client.table("synth_articles")
                .select("source_articles, created_at")
                .gte("created_at", since)
                .order("created_at", desc=True)
                .limit(500)
                .execute()
            )
            for row in (resp.data or []):
                uids = row.get("source_articles") or []
                if isinstance(uids, list):
                    uid_set = {str(u) for u in uids if u}
                    if uid_set:
                        self._prior_source_sets.append(uid_set)
                        used.update(uid_set)
        except Exception as exc:
            self.logger.error("Failed to fetch used source UIDs: %s", exc)
        return used

    def _cluster_overlaps_prior(self, cluster: "ArticleCluster") -> Optional[float]:
        """Return overlap ratio if cluster shares >= threshold UIDs with any
        previously synthesized article's source set, else None."""
        prior = getattr(self, "_prior_source_sets", None) or []
        if not prior:
            return None
        cluster_uids = {a["uid"] for a in cluster.articles}
        if not cluster_uids:
            return None
        best = 0.0
        for prev in prior:
            if not prev:
                continue
            overlap = len(cluster_uids & prev) / len(cluster_uids)
            if overlap > best:
                best = overlap
        return best if best >= CLUSTER_OVERLAP_SKIP_RATIO else None

    def _fetch_recent_articles(self, hours: int = CLUSTER_LOOKBACK_HOURS) -> List[Dict[str, Any]]:
        """Fetch articles from the last N hours, excluding those already used
        as source material for a synthesized article."""
        try:
            client = get_client()
            since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()

            # `articles` now only stores RSS-scraped news, so no filter needed.
            resp = (
                client.table("articles")
                .select("uid, slug, title, category, tags, excerpt, summary_en, source, created_at")
                .gte("created_at", since)
                .order("created_at", desc=True)
                .limit(400)
                .execute()
            )

            rows = resp.data or []
            used_uids = self._fetch_used_source_uids()
            if used_uids:
                before = len(rows)
                rows = [r for r in rows if r.get("uid") not in used_uids]
                self.logger.info(
                    "   ↳ Excluded %d already-synthesized source articles",
                    before - len(rows),
                )
            return rows

        except Exception as exc:
            self.logger.error("Failed to fetch recent articles: %s", exc)
            return []

    def _save_synthesized_article(
        self,
        result: SynthesisResult,
        source_uids: List[str],
        dedup_hash: str,
        story_en: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Save synthesized article to database."""
        try:
            client = get_client()
            
            # Generate unique slug
            slug_base = result.headline.lower().replace(" ", "-")[:50]
            slug_hash = hashlib.md5(result.headline.encode()).hexdigest()[:8]
            slug = f"synth-{slug_base}-{slug_hash}"
            
            # Clean slug
            import re
            slug = re.sub(r'[^a-z0-9-]', '', slug)
            slug = re.sub(r'-+', '-', slug).strip('-')
            
            # synth_articles.category has a FK to categories(slug); make sure
            # the row exists before we insert and never send an empty slug.
            category_slug = (result.category or "other").strip() or "other"
            try:
                upsert_category(category_slug, "", "")
            except Exception as e:
                self.logger.warning("Pre-insert upsert_category failed: %s", e)

            # Best-effort image lookup. Failures are non-fatal -- we just
            # publish without an image.
            image_meta: Optional[Dict[str, Any]] = None
            try:
                image_meta = fetch_image_for_article(result.headline, result.tags)
            except Exception as e:
                self.logger.warning("Image fetch failed: %s", e)
            image_url = (image_meta or {}).get("url", "") if image_meta else ""

            data = {
                "uid": f"synth_{slug_hash}",
                "slug": slug,
                "title": result.headline,
                "title_ne": "",  # Could translate in future
                "url": "",  # No external URL for synthesized
                "excerpt": result.body[:200] + "...",
                "summary_en": result.body[:300],
                "summary_ne": "",
                "meta_desc": result.body[:150],
                "meta_desc_ne": "",
                "tags": result.tags,
                "category": category_slug,
                "story_en": story_en,
                "story_ne": [],
                "image_url": image_url,
                "image_meta": image_meta,
                "source": "AI Synthesis",
                "lang": "en",
                "published_at": datetime.now(timezone.utc).isoformat(),
                # Synthesis-specific fields
                "source_articles": source_uids,
                "ai_model": f"ollama-{self.ollama_model}",
                "dedup_hash": dedup_hash,
                "key_insights": result.key_insights,
                "why_it_matters": result.why_it_matters,
            }
            
            resp = client.table("synth_articles").insert(data).execute()
            
            if resp.data:
                saved = resp.data[0]
                # Detailed logging for the synthesized article
                self.logger.info("=" * 60)
                self.logger.info("✓ SYNTHESIZED ARTICLE SAVED")
                self.logger.info("=" * 60)
                self.logger.info("  Headline: %s", result.headline)
                self.logger.info("  Category: %s", result.category)
                self.logger.info("  Slug: %s", slug)
                self.logger.info("  URL: https://chotomedia.com/articles/%s", slug)
                self.logger.info("  UID: %s", saved.get("uid", "unknown"))
                self.logger.info("  Word count: ~%d", len(result.body.split()))
                self.logger.info("  Source articles used: %d", len(source_uids))
                self.logger.info("  Tags: %s", ", ".join(result.tags[:5]) if result.tags else "none")
                if result.key_insights:
                    self.logger.info("  Key insights:")
                    for i, insight in enumerate(result.key_insights[:3], 1):
                        self.logger.info("    %d. %s", i, insight[:80] + ("..." if len(insight) > 80 else ""))
                self.logger.info("  Body preview: %s...", result.body[:150].replace("\n", " "))
                self.logger.info("=" * 60)
                
                # Update category count
                if result.category:
                    try:
                        upsert_category(result.category, "", "")
                    except Exception as e:
                        self.logger.warning("Failed to update category: %s", e)
                
                return saved
            
            return None
            
        except Exception as exc:
            self.logger.error("Failed to save synthesized article: %s", exc)
            return None

    def _build_story_en(
        self,
        result: SynthesisResult,
        source_articles: List[Dict[str, Any]],
        internal_links: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build structured story_en from AI content blocks and add external source links."""
        # Start with AI-generated content blocks
        story = result.content.copy() if result.content else []
        
        # Add related external sources section
        external_links = []
        seen_urls = set()
        for article in source_articles[:5]:  # Limit to 5 sources
            url = article.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                external_links.append({
                    "url": url,
                    "title": article.get("title", "Related Article"),
                    "source": article.get("source", "External"),
                })
        
        if external_links:
            story.append({
                "type": "related_external",
                "title": "Related Articles",
                "links": external_links,
            })
        
        # Note: Internal links intentionally excluded from story_en as requested
        
        return story

    def _update_internal_links(
        self,
        article_uid: str,
        links_data: List[Dict[str, Any]],
    ) -> bool:
        """Store internal links in the article record."""
        try:
            client = get_client()
            client.table("synth_articles").update({
                "internal_links": links_data,
            }).eq("uid", article_uid).execute()
            return True
        except Exception as exc:
            self.logger.error("Failed to update internal links: %s", exc)
            return False

    async def run(self, target_count: int = TARGET_SYNTHESIZED_COUNT) -> Dict[str, Any]:
        """
        Run the full synthesis workflow.
        
        Args:
            target_count: Target number of synthesized articles to generate
            
        Returns:
            Summary of synthesis run
        """
        self.logger.info("Starting synthesis workflow (target: %d articles)", target_count)
        
        results = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "target_count": target_count,
            "clusters_found": 0,
            "articles_synthesized": 0,
            "articles_failed": 0,
            "duplicates_skipped": 0,
            "completed": False,
        }
        
        synthesized = 0
        failed = 0
        duplicates = 0
        
        try:
            # Step 1: Fetch recent articles
            self.logger.info("📥 STEP 1: Fetching recent articles from database...")
            articles = self._fetch_recent_articles()
            self.logger.info("   ✓ Fetched %d articles for clustering", len(articles))
            
            if len(articles) < MIN_CLUSTER_SIZE:
                self.logger.warning("   ✗ Not enough articles for clustering (need %d)", MIN_CLUSTER_SIZE)
                results["completed"] = True
                return results
            
            # Step 2: Cluster articles
            self.logger.info("📊 STEP 2: Clustering articles by topic...")
            clusters = self._cluster_articles(articles)
            results["clusters_found"] = len(clusters)
            self.logger.info("   ✓ Found %d viable clusters (min %d articles each)", len(clusters), MIN_CLUSTER_SIZE)
            
            # Log cluster details
            for i, c in enumerate(clusters[:5], 1):
                self.logger.info("   Cluster %d: '%s' (%d articles)", i, c.keyword, c.size)
            
            # Step 3: Process each cluster
            self.logger.info("🤖 STEP 3: Synthesizing articles with Ollama/%s...", self.ollama_model)
            
            for cluster in clusters:
                if synthesized >= target_count:
                    self.logger.info("   → Target count reached (%d), stopping", target_count)
                    break
                
                self.logger.info("")
                self.logger.info("─" * 50)
                self.logger.info("Processing cluster: '%s' (%d articles)", cluster.keyword, cluster.size)
                self.logger.info("─" * 50)
                # Log source article titles
                for i, a in enumerate(cluster.articles[:3], 1):
                    self.logger.info("  Source %d: %s", i, a["title"][:70])
                
                # Primary dedup: does this cluster substantially reuse the
                # source UIDs of an already-synthesized article?
                overlap = self._cluster_overlaps_prior(cluster)
                if overlap is not None:
                    duplicates += 1
                    self.logger.info(
                        "  ⚠ Skipping cluster - %.0f%% source overlap with existing synth article",
                        overlap * 100,
                    )
                    continue

                # Secondary dedup: title/preview similarity against prior syntheses.
                combined_titles = " ".join([a["title"] for a in cluster.articles[:3]])
                preview = cluster.articles[0].get("excerpt", "")
                dedup_hash = compute_dedup_hash(combined_titles, preview)

                is_dup, reason = check_duplicate(combined_titles, preview, log_skipped=True)
                if is_dup:
                    duplicates += 1
                    self.logger.info("  ⚠ Skipping cluster - similar article exists (%s)", reason)
                    continue
                
                # Step 3a: Synthesize
                self.logger.info("  → Calling Ollama to synthesize...")
                synthesis_input = cluster.to_synthesis_input()
                result = self.synthesizer.synthesize(synthesis_input)
                
                if not result:
                    failed += 1
                    self.logger.error("  ✗ Synthesis failed for cluster: %s", cluster.keyword)
                    continue
                
                self.logger.info("  ✓ Generated headline: %s", result.headline[:70])
                
                # Step 3b: Enhance for SEO
                self.logger.info("  → Enhancing for SEO...")
                try:
                    enhanced = enhance_article(
                        result.headline,
                        result.body,
                        result.tags,
                    )
                    result.body = enhanced["enhanced_body"]
                    seo_score = enhanced["content_quality_score"]
                    self.logger.info("  ✓ SEO enhancement complete (quality score: %d/100)", seo_score)
                    if enhanced.get("suggestions"):
                        for suggestion in enhanced["suggestions"][:2]:
                            self.logger.info("    SEO note: %s", suggestion)
                except Exception as e:
                    self.logger.warning("  ⚠ SEO enhancement failed: %s", e)
                    enhanced = {"seo_keywords": result.tags}
                
                # Step 3c: Add internal links
                try:
                    linking = add_internal_links(
                        result.headline,
                        result.body,
                        result.category,
                        enhanced.get("seo_keywords", result.tags),
                    )
                    result.body = linking["linked_body"]
                    internal_links = linking["internal_links"]
                    self.logger.info("Added %d internal links", linking["link_count"])
                except Exception as e:
                    self.logger.warning("Internal linking failed: %s", e)
                    internal_links = []
                
                # Step 3d: Build story_en with proper structure including source links
                story_en = self._build_story_en(result, cluster.articles, internal_links)
                
                # Step 3e: Save to DB
                source_uids = [a["uid"] for a in cluster.articles]
                saved = self._save_synthesized_article(result, source_uids, dedup_hash, story_en)
                
                if saved:
                    # Update with internal links
                    if internal_links:
                        self._update_internal_links(saved["uid"], internal_links)
                    # Register this cluster's UIDs so subsequent clusters in
                    # the same run can't re-synthesize the same story.
                    prior = getattr(self, "_prior_source_sets", None)
                    if prior is not None:
                        prior.append({str(u) for u in source_uids if u})
                    synthesized += 1
                    self.logger.info("Successfully synthesized: %s", result.headline[:60])
                else:
                    failed += 1
            
            results["articles_synthesized"] = synthesized
            results["articles_failed"] = failed
            results["duplicates_skipped"] = duplicates
            results["completed"] = True
            
        except Exception as exc:
            self.logger.exception("❌ Synthesis workflow failed with exception")
            results["error"] = str(exc)
        
        results["finished_at"] = datetime.now(timezone.utc).isoformat()
        
        # Final summary with clear visual formatting
        self.logger.info("")
        self.logger.info("╔" + "═" * 58 + "╗")
        self.logger.info("║" + " SYNTHESIS WORKFLOW SUMMARY".center(58) + "║")
        self.logger.info("╠" + "═" * 58 + "╣")
        self.logger.info("║  ✅ Articles synthesized: %-35s ║", str(synthesized))
        self.logger.info("║  ❌ Articles failed:    %-35s ║", str(failed))
        self.logger.info("║  ⚠️  Duplicates skipped: %-35s ║", str(duplicates))
        self.logger.info("║  📊 Clusters found:      %-35s ║", str(results["clusters_found"]))
        self.logger.info("╚" + "═" * 58 + "╝")
        
        if synthesized > 0:
            self.logger.info("")
            self.logger.info("📖 View synthesized articles at: https://chotomedia.com")
            self.logger.info("   (Articles are saved with 'AI Synthesis' as source)")
        
        return results


# Module-level convenience function
_workflow = SynthesisWorkflow()


async def run_synthesis_workflow(target_count: int = TARGET_SYNTHESIZED_COUNT) -> Dict[str, Any]:
    """
    Run the full AI synthesis workflow.
    
    Clusters recent RSS articles by topic, synthesizes each cluster into
    a unique article, enhances for SEO, adds internal links, and saves.
    
    Args:
        target_count: Target number of articles to synthesize (default: 10)
        
    Returns:
        Summary dict with counts and status
    """
    return await _workflow.run(target_count)
