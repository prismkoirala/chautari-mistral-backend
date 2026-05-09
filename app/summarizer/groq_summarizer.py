import os
import json
import asyncio
import logging
import re
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "llama-3.3-70b-versatile"

MAX_RETRIES = 3
RETRY_BASE_DELAY = 30.0  # seconds

_client: Optional[Groq] = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY must be set in the environment.")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


EMPTY_RESULT: Dict[str, Any] = {
    "title_ne": "",
    "summary_en": "",
    "summary_ne": "",
    "meta_desc": "",
    "meta_desc_ne": "",
    "tags": [],
    "category_slug": "",
    "category_name_en": "",
    "category_name_ne": "",
}


SYSTEM_PROMPT = (
    "You are a news summarizer. Return only valid JSON, no markdown, no explanation."
)


def _build_user_prompt(title: str, body: str, source: str, lang: str) -> str:
    return f"""Source: {source}
Original language: {lang}
Title: {title}

Article body:
\"\"\"
{body}
\"\"\"

Return ONLY a single valid JSON object with exactly these fields:
- "title_ne": Nepali (Devanagari) translation of the title.
- "summary_en": A ~150 word neutral English summary of the article.
- "summary_ne": The same summary translated into Nepali (Devanagari).
- "meta_desc": An English SEO meta description, maximum 160 characters.
- "meta_desc_ne": A Nepali (Devanagari) SEO meta description, maximum 160 characters.
- "tags": A JSON array of exactly 5 short lowercase English tags.
- "category_slug": A short lowercase hyphenated slug that best describes the article (e.g. "politics", "street-food", "load-shedding", "foreign-employment"). Invent a Nepal-specific slug if appropriate.
- "category_name_en": Human-readable English name for that category (Title Case).
- "category_name_ne": Nepali (Devanagari) name for that category.

Respond with JSON only."""


def _is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 429:
        return True
    name = type(exc).__name__.lower()
    if "ratelimit" in name or "toomanyrequests" in name:
        return True
    msg = str(exc).lower()
    return (
        "429" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
    )


def _parse_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _chat_sync(client: Groq, user_prompt: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content or ""


async def _chat_with_retry(client: Groq, user_prompt: str) -> str:
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return await asyncio.to_thread(_chat_sync, client, user_prompt)
        except Exception as exc:
            last_exc = exc
            if not _is_rate_limit_error(exc) or attempt == MAX_RETRIES:
                raise
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.warning(
                "Groq rate-limited (attempt %d/%d); sleeping %.0fs: %s",
                attempt,
                MAX_RETRIES,
                delay,
                exc,
            )
            await asyncio.sleep(delay)
    if last_exc:
        raise last_exc
    return ""


async def summarize_article(title: str, body: str, source: str, lang: str) -> Dict[str, Any]:
    """Summarize an article via Groq. Returns a dict with the required fields.

    On any failure, returns a dict with empty-string / empty-list fallbacks.
    """
    if not title or not body:
        return dict(EMPTY_RESULT)

    body = body[:2000]
    user_prompt = _build_user_prompt(title, body, source, lang)

    try:
        client = _get_client()
        raw = (await _chat_with_retry(client, user_prompt)).strip()
        if not raw:
            logger.warning("Empty response from Groq for: %s", title[:80])
            return dict(EMPTY_RESULT)
        data = _parse_json(raw)
    except Exception as exc:
        logger.error("Groq summarization failed for %s: %s", title[:80], exc)
        return dict(EMPTY_RESULT)

    result = dict(EMPTY_RESULT)
    for key in result.keys():
        val = data.get(key, result[key])
        if key == "tags":
            if isinstance(val, list):
                result[key] = [str(t).strip() for t in val if str(t).strip()][:5]
            else:
                result[key] = []
        else:
            result[key] = str(val).strip() if val is not None else ""

    if len(result["meta_desc"]) > 160:
        result["meta_desc"] = result["meta_desc"][:160]
    if len(result["meta_desc_ne"]) > 160:
        result["meta_desc_ne"] = result["meta_desc_ne"][:160]

    return result
