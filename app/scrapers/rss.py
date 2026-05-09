import asyncio
import hashlib
import logging
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import feedparser
import httpx
import newspaper

from app.core.database import article_exists, log_scrape_run, save_article, upsert_category
from app.summarizer.local_summarizer import summarize_article

logger = logging.getLogger(__name__)

FEEDS: List[Dict[str, str]] = [
    {
        "source": "OnlineKhabar",
        "url": "https://www.onlinekhabar.com/feed",
        "lang": "ne",
    },
    {
        "source": "OnlineKhabar English",
        "url": "https://english.onlinekhabar.com/feed",
        "lang": "en",
    },
    {
        "source": "Kathmandu Post",
        "url": "https://kathmandupost.com/rss",
        "lang": "en",
    },
    {
        "source": "Ratopati English",
        "url": "https://english.ratopati.com/feed",
        "lang": "en",
    },
    {
        "source": "Himalayan Times",
        "url": "https://www.thehimalayantimes.com/rss",
        "lang": "en",
    },

        # --- New feeds ---
    {
        "source": "Setopati",
        "url": "https://www.setopati.com/feed",
        "lang": "ne",
    },
    {
        "source": "Nagarik News",
        "url": "https://nagariknews.nagariknetwork.com/feed",
        "lang": "ne",
    },
    { #TODO: fix
        "source": "Gorkhapatra",
        "url": "https://gorkhapatraonline.com/rss",
        "lang": "ne",
    },
    {
        "source": "Annapurna Post",
        "url": "https://annapurnapost.com/rss",
        "lang": "ne",
    },
    {
        "source": "Lokaantar",
        "url": "https://lokaantar.com/rss",
        "lang": "ne",
    },
    {
        "source": "Thaha Khabar",
        "url": "https://thahakhabar.com/feed",
        "lang": "ne",
    },
    {
        "source": "The Annapurna Express",
        "url": "https://theannapurnaexpress.com/rss",
        "lang": "en",
    },
    { #TODO: fix rss
        "source": "Ratopati",
        "url": "https://ratopati.com/feed",
        "lang": "ne",
    },
]

HTTP_TIMEOUT = 20.0
USER_AGENT = (
    "Mozilla/5.0 (compatible; ChotoBot/1.0; +https://chotomedia.com)"
)
_semaphore = asyncio.Semaphore(1)


def _make_uid(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()


def _parse_published(entry: Any) -> Optional[str]:
    for key in ("published", "updated", "pubDate"):
        val = entry.get(key) if isinstance(entry, dict) else getattr(entry, key, None)
        if not val:
            continue
        try:
            dt = parsedate_to_datetime(val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat()
        except (TypeError, ValueError):
            continue
    struct = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if struct:
        try:
            dt = datetime(*struct[:6], tzinfo=timezone.utc)
            return dt.isoformat()
        except Exception:
            pass
    return None


def _extract_excerpt(entry: Any, full_text: Optional[str]) -> str:
    summary = getattr(entry, "summary", None) or entry.get("summary") if isinstance(entry, dict) else None
    if not summary:
        summary = getattr(entry, "description", "") if not isinstance(entry, dict) else entry.get("description", "")
    text = (summary or "").strip()
    if not text and full_text:
        text = full_text.strip()
    if len(text) > 500:
        text = text[:497].rstrip() + "..."
    return text


# Known placeholder / default-banner image URL fragments that some feeds
# attach to every entry (e.g. Ratopati's media:content is always the same
# branded banner). When seen, we ignore the RSS image and fall back to
# newspaper.Article.top_image, which parses the actual article HTML.
BLOCKED_IMAGE_PATTERNS: tuple = (
    "default-banner",
    "ratopati.com/media/setting/",
    "default_image",
    "placeholder",
    "no-image",
    "no_image",
)


def _is_blocked_image(url: Optional[str]) -> bool:
    if not url:
        return True
    low = url.lower()
    return any(p in low for p in BLOCKED_IMAGE_PATTERNS)


def _fetch_full_text(url: str) -> Dict[str, Optional[str]]:
    """Fetch article body and top image. Returns dict with 'text' and 'image'.

    `newspaper.Article(url)` uses the URL as context when resolving relative
    `<img src="...">` paths and picking the hero image, so always pass the
    canonical article URL here (which we do).
    """
    try:
        article = newspaper.Article(url)
        article.download()
        article.parse()
        image = article.top_image or article.meta_img or None
        if _is_blocked_image(image):
            image = None
        return {
            "text": article.text or None,
            "image": image,
        }
    except Exception as exc:
        logger.warning("newspaper failed for %s: %s", url, exc)
        return {"text": None, "image": None}


def _extract_image_from_entry(entry: Any) -> Optional[str]:
    """Pull an image URL from common RSS fields: media:content, media:thumbnail,
    enclosures, or an <img> tag inside the summary/description HTML.

    Any URL matching BLOCKED_IMAGE_PATTERNS is skipped (e.g. Ratopati's
    default banner) so the caller falls back to newspaper's top_image.
    """
    def _get(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    # media:content / media:thumbnail (lists of dicts with 'url').
    for key in ("media_content", "media_thumbnail"):
        media = _get(entry, key)
        if media:
            for item in media:
                url = item.get("url") if isinstance(item, dict) else None
                if url and not _is_blocked_image(url):
                    return url

    # Enclosures.
    enclosures = _get(entry, "enclosures") or []
    for enc in enclosures:
        href = enc.get("href") if isinstance(enc, dict) else None
        etype = (enc.get("type") if isinstance(enc, dict) else "") or ""
        if (
            href
            and not _is_blocked_image(href)
            and (
                "image" in etype
                or href.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif"))
            )
        ):
            return href

    # <img src="..."> inside summary / description HTML.
    for key in ("summary", "description", "content"):
        val = _get(entry, key)
        if isinstance(val, list) and val:
            val = val[0].get("value") if isinstance(val[0], dict) else None
        if isinstance(val, str):
            match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', val, re.IGNORECASE)
            if match:
                candidate = match.group(1)
                if not _is_blocked_image(candidate):
                    return candidate

    return None


async def _fetch_feed(client: httpx.AsyncClient, feed: Dict[str, str]) -> List[Any]:
    try:
        resp = await client.get(feed["url"])
        resp.raise_for_status()
    except Exception as exc:
        logger.error("Failed to fetch feed %s: %s", feed["url"], exc)
        return []
    parsed = feedparser.parse(resp.content)
    return parsed.entries or []


async def _process_entry(entry: Any, feed: Dict[str, str]) -> bool:
    async with _semaphore:
        url = getattr(entry, "link", None) or (entry.get("link") if isinstance(entry, dict) else None)
        title = getattr(entry, "title", None) or (entry.get("title") if isinstance(entry, dict) else None)
        if not url or not title:
            return False

        uid = _make_uid(url)
        try:
            if await article_exists(uid):
                return False
        except Exception as exc:
            logger.error("article_exists check failed for %s: %s", url, exc)
            return False

        parsed = await asyncio.to_thread(_fetch_full_text, url)
        full_text = parsed.get("text")
        image_url = _extract_image_from_entry(entry) or parsed.get("image") or ""
        excerpt = _extract_excerpt(entry, full_text)
        published_at = _parse_published(entry)

        body_for_ai = (full_text or excerpt or "").strip()
        try:
            ai = await summarize_article(
                title=title.strip(),
                body=body_for_ai,
                source=feed["source"],
                lang=feed["lang"],
            )
            await asyncio.sleep(3)
        except Exception as exc:
            logger.error("summarize_article failed for %s: %s", url, exc)
            await asyncio.sleep(3)
            ai = {
                "title": title.strip(),
                "title_ne": "",
                "summary_en": "",
                "summary_ne": "",
                "meta_desc": "",
                "meta_desc_ne": "",
                "tags": [],
                "category": "other",
                "category_name_en": "Other",
                "category_name_ne": "अन्य",
                "story_en": [],
                "story_ne": [],
            }

        category_slug = ai.get("category") or ai.get("category_slug") or "other"
        try:
            await upsert_category(
                slug=category_slug,
                name_en=ai.get("category_name_en") or "",
                name_ne=ai.get("category_name_ne") or "",
            )
        except Exception as exc:
            logger.error(
                "upsert_category failed for %s; falling back to 'other': %s",
                category_slug,
                exc,
            )
            category_slug = "other"

        # Build a URL-friendly slug: pretty part from the (translated) title
        # plus a short uid fragment so it is globally unique across the table.
        base_slug = (ai.get("slug") or "").strip("-")
        slug = f"{base_slug}-{uid[:8]}" if base_slug else uid[:12]

        data = {
            "uid": uid,
            "slug": slug,
            "title": (ai.get("title") or title).strip(),
            "title_ne": ai.get("title_ne") or "",
            "url": url,
            "excerpt": excerpt,
            "summary_en": ai.get("summary_en") or "",
            "summary_ne": ai.get("summary_ne") or "",
            "meta_desc": ai.get("meta_desc") or "",
            "meta_desc_ne": ai.get("meta_desc_ne") or "",
            "tags": ai.get("tags") or [],
            "category": category_slug,
            "story_en": ai.get("story_en") or [],
            "story_ne": ai.get("story_ne") or [],
            "image_url": image_url,
            "source": feed["source"],
            "lang": feed["lang"],
            "published_at": published_at,
        }

        try:
            await save_article(data)
            logger.info("Saved: [%s] %s", feed["source"], title[:80])
            return True
        except Exception as exc:
            logger.error("Failed to save %s: %s", url, exc)
            return False


async def run_all_scrapers(triggered_by: str = "scheduler") -> Dict[str, Any]:
    """Fetch all RSS feeds, download full articles, and save new ones.

    Also logs a row to `scrape_runs` in Supabase when the run completes.
    """
    logger.info("Starting RSS scrape run for %d feeds", len(FEEDS))
    headers = {"User-Agent": USER_AGENT}

    started_at = datetime.now(timezone.utc)
    total = 0
    saved = 0
    failed = 0
    run_error: Optional[str] = None

    try:
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT, headers=headers, follow_redirects=True
        ) as client:
            feed_entries = await asyncio.gather(
                *[_fetch_feed(client, feed) for feed in FEEDS]
            )

            tasks = []
            for feed, entries in zip(FEEDS, feed_entries):
                for entry in entries:
                    total += 1
                    tasks.append(_process_entry(entry, feed))

            processed = await asyncio.gather(*tasks, return_exceptions=True)
            for r in processed:
                if isinstance(r, Exception):
                    failed += 1
                elif r is True:
                    saved += 1
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Scrape run crashed")

    finished_at = datetime.now(timezone.utc)
    duration_ms = int((finished_at - started_at).total_seconds() * 1000)

    if run_error:
        status = "failed"
    elif failed > 0:
        status = "partial"
    else:
        status = "success"

    results: Dict[str, Any] = {
        "total": total,
        "saved": saved,
        "failed": failed,
        "status": status,
        "duration_ms": duration_ms,
    }
    logger.info("Scrape run complete: %s", results)

    await log_scrape_run(
        {
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "duration_ms": duration_ms,
            "total_entries": total,
            "saved_count": saved,
            "failed_count": failed,
            "status": status,
            "error": run_error,
            "triggered_by": triggered_by,
        }
    )

    return results
