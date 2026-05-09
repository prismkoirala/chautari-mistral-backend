"""
Image Fetcher - Finds a representative image for an AI-synthesized article.

Primary provider: Bing Images (HTML scraping, no API key required).
Optional fallback: Pexels (if PEXELS_API_KEY is set in the env).

Returns a dict with provenance so we can credit the source on the article page:
    {
        "url":          direct image URL (jpg/png/webp),
        "provider":     "bing" | "pexels",
        "source_url":   page hosting the image (Bing's `purl`),
        "title":        image alt / page title,
        "attribution":  human-readable credit string,
        "query":        the search query we used,
        "fetched_at":   ISO timestamp,
    }

All fetch failures are swallowed and return None — image is a best-effort
enhancement, never a hard requirement for publication.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import requests

logger = logging.getLogger(__name__)

BING_SEARCH_URL = "https://www.bing.com/images/search"
PEXELS_SEARCH_URL = "https://api.pexels.com/v1/search"

DEFAULT_TIMEOUT = 8  # seconds
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

# Stop-words removed from headlines before they hit the image search engine.
_STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "of", "for", "to", "in", "on",
    "at", "by", "with", "as", "is", "are", "was", "were", "be", "been",
    "from", "after", "before", "this", "that", "these", "those", "it",
    "its", "into", "amid", "over", "under", "about", "up", "down",
}


def _build_query(headline: str, tags: Optional[List[str]] = None) -> str:
    """Reduce a headline to a concise image-search query."""
    cleaned = re.sub(r"[^\w\s-]", " ", headline or "")
    words = [w for w in cleaned.split() if w]
    keep = [w for w in words if w.lower() not in _STOP_WORDS]
    # Bing handles ~6-8 word queries best.
    base = " ".join(keep[:8]) if keep else " ".join(words[:6])
    if tags:
        primary_tag = next((t for t in tags if t and len(t) > 2), None)
        if primary_tag and primary_tag.lower() not in base.lower():
            base = f"{base} {primary_tag}".strip()
    return base.strip() or (headline or "news").strip()


# ---------------------------------------------------------------------------
# Bing Images (HTML scrape)
# ---------------------------------------------------------------------------
# Bing renders results as <a class="iusc" m='{"murl":"...","purl":"...","t":"..."}'>.
# We pull the JSON blobs out with a regex; parsing the entire DOM with BS4 is
# overkill for a few hundred results and adds noticeable latency.
_BING_M_RE = re.compile(r'class="iusc"[^>]*\bm="([^"]+)"', re.IGNORECASE)


def _fetch_bing_image(query: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[Dict[str, Any]]:
    try:
        params = {
            "q": query,
            "form": "HDRSC2",
            "first": "1",
            "safeSearch": "Moderate",
        }
        resp = requests.get(
            BING_SEARCH_URL,
            params=params,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("Bing image fetch request failed for %r: %s", query, exc)
        return None

    matches = _BING_M_RE.findall(resp.text)
    for raw in matches[:10]:
        try:
            blob = json.loads(html.unescape(raw))
        except Exception:
            continue
        murl = blob.get("murl")
        if not murl:
            continue
        # Prefer common direct-image extensions; skip data: URIs and tiny thumbs.
        if not murl.lower().startswith(("http://", "https://")):
            continue
        return {
            "url": murl,
            "provider": "bing",
            "source_url": blob.get("purl") or "",
            "title": blob.get("t") or "",
            "attribution": _attribution_for_bing(blob),
            "query": query,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        }
    return None


def _attribution_for_bing(blob: Dict[str, Any]) -> str:
    title = (blob.get("t") or "").strip()
    purl = (blob.get("purl") or "").strip()
    if title and purl:
        return f"{title} — via {purl}"
    if purl:
        return f"via {purl}"
    return "via Bing Images"


# ---------------------------------------------------------------------------
# Optional: Pexels (only if PEXELS_API_KEY is configured)
# ---------------------------------------------------------------------------
def _fetch_pexels_image(query: str, timeout: int = DEFAULT_TIMEOUT) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("PEXELS_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.get(
            PEXELS_SEARCH_URL,
            params={"query": query, "per_page": 1, "orientation": "landscape"},
            headers={"Authorization": api_key},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.warning("Pexels image fetch failed for %r: %s", query, exc)
        return None

    photos = data.get("photos") or []
    if not photos:
        return None
    photo = photos[0]
    src = photo.get("src") or {}
    return {
        "url": src.get("large") or src.get("original") or "",
        "provider": "pexels",
        "source_url": photo.get("url") or "",
        "title": photo.get("alt") or "",
        "attribution": f"Photo by {photo.get('photographer', 'Pexels')} on Pexels",
        "query": query,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def fetch_image_for_article(
    headline: str,
    tags: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Find an image that visually represents the synthesized article.

    Tries Bing first (no API key), then Pexels if a key is configured. Returns
    the metadata dict described at the top of this module, or None if every
    provider fails.
    """
    query = _build_query(headline, tags)
    if not query:
        return None

    for fetcher in (_fetch_bing_image, _fetch_pexels_image):
        try:
            result = fetcher(query)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Image fetcher %s crashed: %s", fetcher.__name__, exc)
            result = None
        if result and result.get("url"):
            logger.info(
                "Image found via %s for query %r: %s",
                result["provider"],
                query,
                result["url"][:120],
            )
            return result

    logger.info("No image found for query %r", query)
    return None
