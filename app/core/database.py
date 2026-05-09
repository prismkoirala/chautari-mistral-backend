import os
import asyncio
import logging
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

_client: Optional[Client] = None


def get_client() -> Client:
    global _client
    if _client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError(
                "SUPABASE_URL and SUPABASE_KEY must be set in the environment."
            )
        _client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _client


async def article_exists(uid: str) -> bool:
    """Return True if an article with the given uid is already stored."""
    def _query():
        client = get_client()
        resp = (
            client.table("articles")
            .select("uid")
            .eq("uid", uid)
            .limit(1)
            .execute()
        )
        return bool(resp.data)

    return await asyncio.to_thread(_query)


async def save_article(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert an article row. Returns inserted row or None on failure."""
    def _insert():
        client = get_client()
        resp = client.table("articles").insert(data).execute()
        return resp.data[0] if resp.data else None

    return await asyncio.to_thread(_insert)


logger = logging.getLogger(__name__)


# Baseline categories inserted once at startup. Article counts stay at 0 for
# unused ones; `upsert_category` handles increments and auto-creation of new
# slugs returned by the summarizer.
SEED_CATEGORIES: List[Dict[str, str]] = [
    {"slug": "politics",           "name_en": "Politics",           "name_ne": "राजनीति"},
    {"slug": "business",           "name_en": "Business",           "name_ne": "व्यापार"},
    {"slug": "sports",             "name_en": "Sports",             "name_ne": "खेलकूद"},
    {"slug": "entertainment",      "name_en": "Entertainment",      "name_ne": "मनोरञ्जन"},
    {"slug": "technology",         "name_en": "Technology",         "name_ne": "प्रविधि"},
    {"slug": "health",             "name_en": "Health",             "name_ne": "स्वास्थ्य"},
    {"slug": "world",              "name_en": "World",              "name_ne": "विश्व"},
    {"slug": "education",          "name_en": "Education",          "name_ne": "शिक्षा"},
    {"slug": "tourism",            "name_en": "Tourism",            "name_ne": "पर्यटन"},
    {"slug": "crime",              "name_en": "Crime",              "name_ne": "अपराध"},
    {"slug": "foreign-employment", "name_en": "Foreign Employment", "name_ne": "वैदेशिक रोजगार"},
    {"slug": "load-shedding",     "name_en": "Load Shedding",       "name_ne": "लोडसेडिङ"},
    {"slug": "earthquake",         "name_en": "Earthquake",         "name_ne": "भूकम्प"},
    {"slug": "weather",            "name_en": "Weather",            "name_ne": "मौसम"},
    {"slug": "culture",            "name_en": "Culture",            "name_ne": "कला र संस्कृति"},
    {"slug": "opinion",            "name_en": "Opinion",            "name_ne": "विचार"},
    {"slug": "agriculture",        "name_en": "Agriculture",        "name_ne": "कृषि"},
    {"slug": "environment",        "name_en": "Environment",        "name_ne": "वातावरण"},
    {"slug": "other",              "name_en": "Other",              "name_ne": "अन्य"},
]


async def log_scrape_run(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Insert a row into `scrape_runs`. Never raises — logs and returns None on failure."""
    def _insert():
        client = get_client()
        resp = client.table("scrape_runs").insert(data).execute()
        return resp.data[0] if resp.data else None

    try:
        return await asyncio.to_thread(_insert)
    except Exception as exc:
        logger.error("log_scrape_run failed: %s", exc)
        return None


async def seed_categories() -> int:
    """Insert baseline categories that are missing. Returns number inserted.

    Existing rows are left untouched (article_count is preserved).
    """
    def _seed() -> int:
        client = get_client()
        existing_resp = client.table("categories").select("slug").execute()
        existing_slugs = {row["slug"] for row in (existing_resp.data or [])}

        to_insert = [
            {**cat, "article_count": 0}
            for cat in SEED_CATEGORIES
            if cat["slug"] not in existing_slugs
        ]
        if not to_insert:
            return 0

        client.table("categories").insert(to_insert).execute()
        return len(to_insert)

    try:
        inserted = await asyncio.to_thread(_seed)
        if inserted:
            logger.info("Seeded %d baseline categories", inserted)
        return inserted
    except Exception as exc:
        logger.error("seed_categories failed: %s", exc)
        return 0


async def upsert_category(
    slug: str, name_en: str, name_ne: str
) -> Optional[Dict[str, Any]]:
    """Insert a category if slug is new, else increment its article_count by 1.

    Returns the resulting row or None on failure / empty slug.
    """
    if not slug:
        return None

    def _upsert():
        client = get_client()
        existing = (
            client.table("categories")
            .select("slug, article_count")
            .eq("slug", slug)
            .limit(1)
            .execute()
        )
        if existing.data:
            current = existing.data[0].get("article_count") or 0
            resp = (
                client.table("categories")
                .update({"article_count": current + 1})
                .eq("slug", slug)
                .execute()
            )
            return resp.data[0] if resp.data else existing.data[0]

        resp = (
            client.table("categories")
            .insert(
                {
                    "slug": slug,
                    "name_en": name_en or slug,
                    "name_ne": name_ne or "",
                    "article_count": 1,
                }
            )
            .execute()
        )
        return resp.data[0] if resp.data else None

    return await asyncio.to_thread(_upsert)


async def check_dedup_hash(dedup_hash: str) -> bool:
    """Check if an article with the given dedup_hash already exists."""
    def _check():
        client = get_client()
        resp = (
            client.table("articles")
            .select("uid")
            .eq("dedup_hash", dedup_hash)
            .limit(1)
            .execute()
        )
        return bool(resp.data)
    
    try:
        return await asyncio.to_thread(_check)
    except Exception as exc:
        logger.error("check_dedup_hash failed: %s", exc)
        return False


async def get_articles_for_synthesis(
    hours: int = 24,
    limit: int = 200
) -> List[Dict[str, Any]]:
    """
    Fetch recent articles suitable for synthesis clustering.
    
    Args:
        hours: Look back this many hours
        limit: Max articles to return
        
    Returns:
        List of article dicts
    """
    def _fetch():
        client = get_client()
        from datetime import datetime, timezone, timedelta
        
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        
        resp = (
            client.table("articles")
            .select(
                "uid, slug, title, category, tags, excerpt, summary_en, "
                "summary_ne, source, created_at, is_ai_synthesized"
            )
            .eq("is_ai_synthesized", False)
            .gte("created_at", since)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return resp.data or []
    
    try:
        return await asyncio.to_thread(_fetch)
    except Exception as exc:
        logger.error("get_articles_for_synthesis failed: %s", exc)
        return []


async def get_synthesized_articles_count(hours: int = 24) -> int:
    """Count how many AI-synthesized articles were created in last N hours."""
    def _count():
        client = get_client()
        from datetime import datetime, timezone, timedelta
        
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        
        resp = (
            client.table("articles")
            .select("uid")
            .eq("is_ai_synthesized", True)
            .gte("created_at", since)
            .execute()
        )
        return len(resp.data) if resp.data else 0
    
    try:
        return await asyncio.to_thread(_count)
    except Exception as exc:
        logger.error("get_synthesized_articles_count failed: %s", exc)
        return 0
