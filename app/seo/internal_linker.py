"""
Internal Linker - Adds contextual internal links to articles.

Finds 3-5 related existing articles and inserts contextual links in the body
to improve SEO and site navigation.
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple
from difflib import SequenceMatcher

from app.core.database import get_client

logger = logging.getLogger(__name__)

MAX_LINKS_PER_ARTICLE = 5
MIN_LINKS_PER_ARTICLE = 3
SIMILARITY_THRESHOLD = 0.3


class InternalLink:
    """Represents an internal link to be inserted."""
    
    def __init__(
        self,
        target_slug: str,
        target_title: str,
        anchor_text: str,
        reason: str,
        position: int = 0,
    ):
        self.target_slug = target_slug
        self.target_title = target_title
        self.anchor_text = anchor_text
        self.reason = reason
        self.position = position

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_slug": self.target_slug,
            "target_title": self.target_title,
            "anchor_text": self.anchor_text,
            "reason": self.reason,
        }


class InternalLinker:
    """Finds and inserts internal links into articles."""

    def __init__(self, max_links: int = MAX_LINKS_PER_ARTICLE):
        self.max_links = max_links
        self.logger = logging.getLogger(__name__)

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using SequenceMatcher."""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()

    def _extract_keywords_from_text(self, text: str) -> set:
        """Extract meaningful keywords from text."""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into',
            'through', 'during', 'before', 'after', 'above', 'below',
            'between', 'among', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must', 'can',
            'this', 'that', 'these', 'those', 'they', 'them', 'their',
            'said', 'each', 'which', 'time', 'years', 'people', 'way',
            'day', 'man', 'new', 'like', 'use', 'her', 'now', 'than',
            'its', 'also', 'how', 'when', 'where', 'what', 'who', 'why',
        }
        
        words = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        return {w for w in words if w not in stop_words}

    def _find_related_articles(
        self,
        title: str,
        body: str,
        category: str,
        keywords: List[str],
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Find existing articles related to the given content.
        
        Args:
            title: Article title
            body: Article body
            category: Article category
            keywords: Article keywords/tags
            limit: Max articles to fetch for comparison
            
        Returns:
            List of related articles sorted by relevance
        """
        related = []
        full_text = f"{title} {body[:500]}"
        content_keywords = self._extract_keywords_from_text(full_text)
        
        try:
            client = get_client()
            
            # Query strategy 1: Same category articles
            # Link to other published synth_articles (RSS rows aren't surfaced on the public site).
            resp_category = (
                client.table("synth_articles")
                .select("uid, slug, title, category, tags, excerpt, summary_en")
                .eq("category", category)
                .limit(limit)
                .execute()
            )
            
            # Query strategy 2: Articles with matching tags
            tag_matches = []
            if keywords:
                # Use contains for JSONB array - each keyword separately
                for keyword in keywords[:3]:
                    try:
                        # Use cs (contains) operator for JSONB arrays
                        resp = (
                            client.table("synth_articles")
                            .select("uid, slug, title, category, tags, excerpt, summary_en")
                            .not_.eq("slug", "")  # Ensure we have valid articles
                            .limit(limit * 2)
                            .execute()
                        )
                        # Filter client-side for tags containing keyword
                        if resp.data:
                            for article in resp.data:
                                article_tags = article.get("tags") or []
                                if isinstance(article_tags, list):
                                    if any(keyword.lower() in str(tag).lower() for tag in article_tags):
                                        tag_matches.append(article)
                    except Exception:
                        # Skip if query fails
                        continue
            
            # Combine and deduplicate
            all_candidates = []
            seen_slugs = set()
            
            for article in (resp_category.data or []) + tag_matches:
                if article["slug"] in seen_slugs:
                    continue
                seen_slugs.add(article["slug"])
                all_candidates.append(article)
            
            # Score each candidate
            scored = []
            for article in all_candidates[:limit * 2]:
                article_text = f"{article['title']} {article.get('excerpt', '') or article.get('summary_en', '')}"
                
                # Calculate similarity
                similarity = self._calculate_similarity(full_text, article_text)
                
                # Bonus for matching keywords
                article_keywords = self._extract_keywords_from_text(article_text)
                keyword_overlap = len(content_keywords & article_keywords)
                keyword_score = keyword_overlap / max(1, len(content_keywords))
                
                # Combined score
                combined_score = (similarity * 0.6) + (keyword_score * 0.4)
                
                scored.append({
                    "article": article,
                    "score": combined_score,
                })
            
            # Sort by score descending
            scored.sort(key=lambda x: x["score"], reverse=True)
            
            # Return top matches above threshold
            for item in scored:
                if item["score"] >= SIMILARITY_THRESHOLD:
                    related.append(item["article"])
                    if len(related) >= self.max_links:
                        break
                        
        except Exception as exc:
            self.logger.error("find_related_articles failed: %s", exc)
        
        return related

    def _generate_anchor_text(
        self,
        target_title: str,
        context: str,
        keywords: List[str],
    ) -> str:
        """
        Generate natural anchor text for a link.
        
        Args:
            target_title: Title of the target article
            context: Surrounding text where link will go
            keywords: Relevant keywords
            
        Returns:
            Anchor text string
        """
        # Prefer using the target title or a relevant phrase from it
        title_words = target_title.split()
        
        # Option 1: Use first 3-5 words of title
        if len(title_words) >= 3:
            anchor = " ".join(title_words[:4]).rstrip(",.;:-")
            if len(anchor) > 10:
                return anchor
        
        # Option 2: Use keyword + "more"
        if keywords:
            return f"more on {keywords[0]}"
        
        # Option 3: Fallback to short title
        return target_title[:50]

    def _insert_links_into_body(
        self,
        body: str,
        links: List[InternalLink],
    ) -> str:
        """
        Insert contextual links into article body.
        
        Args:
            body: Original article body
            links: Links to insert
            
        Returns:
            Body with links inserted
        """
        paragraphs = body.split('\n\n')
        modified_paragraphs = []
        links_inserted = 0
        
        for i, para in enumerate(paragraphs):
            modified = para
            
            # Try to insert a link in every other paragraph (don't cluster)
            if i % 2 == 1 and links_inserted < len(links):
                link = links[links_inserted]
                
                # Find a good insertion point (end of paragraph or near keywords)
                sentences = re.split(r'(?<=[.!?])\s+', para)
                
                if sentences:
                    # Insert link at end of first sentence or middle of paragraph
                    if len(sentences) >= 2:
                        anchor = self._generate_anchor_text(
                            link.target_title,
                            para,
                            [],
                        )
                        # Insert: "Related: <a href=...>anchor</a>"
                        insert_pos = len(sentences[1]) if len(sentences[1]) < 100 else len(sentences[0])
                        insert_text = f' <a href="/articles/{link.target_slug}">{anchor}</a>'
                        modified = sentences[1] + insert_text + " ".join(sentences[2:])
                        modified = sentences[0] + " " + modified
                    else:
                        # Single sentence - append at end
                        anchor = self._generate_anchor_text(link.target_title, para, [])
                        modified = para.rstrip('.') + f'. <a href="/articles/{link.target_slug}">{anchor}</a>.'
                    
                    links_inserted += 1
            
            modified_paragraphs.append(modified)
        
        return '\n\n'.join(modified_paragraphs)

    def find_internal_links(
        self,
        title: str,
        body: str,
        category: str,
        keywords: List[str],
    ) -> Tuple[List[InternalLink], List[Dict[str, Any]]]:
        """
        Find and create internal links for an article.
        
        Args:
            title: Article title
            body: Article body
            category: Article category
            keywords: Article keywords/tags
            
        Returns:
            Tuple of (InternalLink objects, raw article data for storage)
        """
        self.logger.info("Finding internal links for: %s", title[:60])
        
        # Find related articles
        related = self._find_related_articles(title, body, category, keywords)
        
        if len(related) < MIN_LINKS_PER_ARTICLE:
            self.logger.warning(
                "Only found %d related articles (need %d)",
                len(related), MIN_LINKS_PER_ARTICLE
            )
        
        links = []
        for article in related[:self.max_links]:
            anchor = self._generate_anchor_text(article["title"], body, keywords)
            
            # Generate reason for linking
            reason = f"Related {article['category']} content"
            if article.get('tags'):
                shared_tags = set(keywords) & set(article.get('tags', []))
                if shared_tags:
                    reason = f"Shared topic: {', '.join(list(shared_tags)[:2])}"
            
            link = InternalLink(
                target_slug=article["slug"],
                target_title=article["title"],
                anchor_text=anchor,
                reason=reason,
            )
            links.append(link)
        
        # Prepare link data for JSONB storage
        links_data = [link.to_dict() for link in links]
        
        return links, links_data

    def add_internal_links(
        self,
        title: str,
        body: str,
        category: str,
        keywords: List[str],
    ) -> Dict[str, Any]:
        """
        Full internal linking process.
        
        Args:
            title: Article title
            body: Article body
            category: Article category
            keywords: Article keywords
            
        Returns:
            Dict with linked_body, internal_links list, and link_count
        """
        links, links_data = self.find_internal_links(title, body, category, keywords)
        
        if not links:
            return {
                "linked_body": body,
                "internal_links": [],
                "link_count": 0,
            }
        
        # Insert links into body
        linked_body = self._insert_links_into_body(body, links)
        
        return {
            "linked_body": linked_body,
            "internal_links": links_data,
            "link_count": len(links),
        }


# Module-level convenience function
_linker = InternalLinker()


def find_internal_links(
    title: str,
    body: str,
    category: str,
    keywords: List[str],
) -> Tuple[List[InternalLink], List[Dict[str, Any]]]:
    """
    Find internal links for an article.
    
    Returns:
        Tuple of (InternalLink objects, JSON-serializable link data)
    """
    return _linker.find_internal_links(title, body, category, keywords)


def add_internal_links(
    title: str,
    body: str,
    category: str,
    keywords: List[str],
) -> Dict[str, Any]:
    """
    Full internal linking with body modification.
    
    Returns:
        Dict with linked_body, internal_links, link_count
    """
    return _linker.add_internal_links(title, body, category, keywords)
