"""
Dedup Engine - Prevents plagiarism by detecting duplicate/similar articles.

Uses SHA256 hashing for exact matches and difflib.SequenceMatcher for fuzzy
similarity detection on titles and content previews.
"""

import hashlib
import logging
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

from app.core.database import get_client

logger = logging.getLogger(__name__)

# Similarity threshold for fuzzy matching (0.85 = 85% similar)
SIMILARITY_THRESHOLD = 0.85


def compute_dedup_hash(title: str, body: str) -> str:
    """
    Calculate dedup_hash = SHA256(title + body[:500])
    
    Args:
        title: Article title
        body: Article body text (will be truncated to first 500 chars)
    
    Returns:
        Hex digest of SHA256 hash
    """
    content = f"{title.strip().lower()}{body[:500].strip().lower()}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, remove extra whitespace."""
    return " ".join(text.lower().split())


def _calculate_similarity(text1: str, text2: str) -> float:
    """Calculate similarity ratio between two texts using SequenceMatcher."""
    return SequenceMatcher(None, _normalize_text(text1), _normalize_text(text2)).ratio()


class DedupEngine:
    """Engine for detecting duplicate or plagiarized articles."""

    def __init__(self, similarity_threshold: float = SIMILARITY_THRESHOLD):
        self.similarity_threshold = similarity_threshold
        self.logger = logging.getLogger(__name__)

    def check_exact_duplicate(self, dedup_hash: str) -> bool:
        """
        Check if an article with exact same dedup_hash exists in DB.
        
        Args:
            dedup_hash: SHA256 hash to check
            
        Returns:
            True if duplicate found
        """
        try:
            client = get_client()
            resp = (
                client.table("synth_articles")
                .select("uid")
                .eq("dedup_hash", dedup_hash)
                .limit(1)
                .execute()
            )
            return bool(resp.data)
        except Exception as exc:
            self.logger.error("check_exact_duplicate failed: %s", exc)
            return False

    def find_similar_articles(
        self, title: str, body: str
    ) -> List[Tuple[str, float, str]]:
        """
        Find articles with fuzzy similarity > threshold.
        
        Args:
            title: Article title to compare
            body: Article body to compare (first 1000 chars used)
            
        Returns:
            List of (uid, similarity_score, title) tuples for similar articles
        """
        similar = []
        preview = body[:1000]
        
        try:
            client = get_client()
            # Compare against existing AI-synthesized articles only.
            resp = (
                client.table("synth_articles")
                .select("uid, title, excerpt, summary_en, summary_ne")
                .order("created_at", desc=True)
                .limit(100)
                .execute()
            )
            
            if not resp.data:
                return similar
                
            for article in resp.data:
                existing_title = article.get("title", "")
                existing_body = article.get("excerpt", "") or article.get("summary_en", "") or article.get("summary_ne", "")
                
                # Compare titles (weighted more heavily)
                title_sim = _calculate_similarity(title, existing_title)
                
                # Compare content preview
                content_sim = _calculate_similarity(preview, existing_body)
                
                # Combined score (title similarity weighted 60%, content 40%)
                combined_sim = (title_sim * 0.6) + (content_sim * 0.4)
                
                if combined_sim >= self.similarity_threshold:
                    similar.append((
                        article["uid"],
                        round(combined_sim, 3),
                        existing_title
                    ))
                    
        except Exception as exc:
            self.logger.error("find_similar_articles failed: %s", exc)
            
        return similar

    def check_duplicate(
        self, title: str, body: str, log_skipped: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """
        Full duplicate check: exact hash match OR fuzzy similarity > threshold.
        
        Args:
            title: Article title
            body: Article body text
            log_skipped: Whether to log when skipping duplicates
            
        Returns:
            (is_duplicate, reason) tuple. is_duplicate=True if should skip.
        """
        # First check exact hash match
        dedup_hash = compute_dedup_hash(title, body)
        
        if self.check_exact_duplicate(dedup_hash):
            if log_skipped:
                self.logger.info("Skipping exact duplicate: %s", title[:80])
            return True, "exact_hash_match"
        
        # Then check fuzzy similarity
        similar = self.find_similar_articles(title, body)
        
        if similar:
            best_match = max(similar, key=lambda x: x[1])
            if log_skipped:
                self.logger.info(
                    "Skipping similar article (%.1f%% match): %s | similar to: %s",
                    best_match[1] * 100,
                    title[:80],
                    best_match[2][:80]
                )
            return True, f"fuzzy_match_{best_match[1]}"
        
        return False, None


# Module-level convenience functions
_dedup_engine = DedupEngine()


def check_duplicate(title: str, body: str, log_skipped: bool = True) -> Tuple[bool, Optional[str]]:
    """Check if article is a duplicate. Returns (is_duplicate, reason)."""
    return _dedup_engine.check_duplicate(title, body, log_skipped)


def compute_dedup_hash(title: str, body: str) -> str:
    """Calculate dedup_hash for an article."""
    return hashlib.sha256(
        f"{title.strip().lower()}{body[:500].strip().lower()}".encode("utf-8")
    ).hexdigest()
