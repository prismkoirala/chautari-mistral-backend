from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
from deep_translator import GoogleTranslator
from langdetect import detect
import asyncio
import nltk
import re

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

CATEGORY_NE = {
    "politics":           "राजनीति",
    "business":           "व्यापार",
    "sports":             "खेलकूद",
    "entertainment":      "मनोरञ्जन",
    "technology":         "प्रविधि",
    "health":             "स्वास्थ्य",
    "world":              "विश्व",
    "education":          "शिक्षा",
    "tourism":            "पर्यटन",
    "crime":              "अपराध",
    "foreign-employment": "वैदेशिक रोजगार",
    "load-shedding":      "लोडसेडिङ",
    "earthquake":         "भूकम्प",
    "weather":            "मौसम",
    "culture":            "कला र संस्कृति",
    "opinion":            "विचार",
    "agriculture":        "कृषि",
    "environment":        "वातावरण",
    "other":              "अन्य",
}

KEYWORDS = {
    "politics":           ["minister", "parliament", "government", "party", "election", "pm ", "president", "congress", "uml", "maoist", "prachanda", "oli", "deuba"],
    "business":           ["bank", "economy", "market", "stock", "nepse", "revenue", "trade", "investment", "gdp", "inflation", "budget"],
    "sports":             ["cricket", "football", "match", "tournament", "player", "team", "goal", "nepal squad", "olympic", "volleyball"],
    "entertainment":      ["film", "movie", "song", "actor", "actress", "music", "festival", "award", "cinema", "singer"],
    "technology":         ["tech", "app", "software", "internet", "digital", "cyber", "startup", "ai ", "artificial intelligence", "gadget"],
    "health":             ["hospital", "disease", "health", "doctor", "medicine", "covid", "virus", "dengue", "vaccine", "cancer"],
    "world":              ["india", "china", "usa", "united nations", "international", "global", "foreign", "washington", "beijing", "delhi"],
    "education":          ["school", "university", "student", "exam", "college", "education", "scholarship", "see result", "teacher"],
    "tourism":            ["tourism", "trekking", "everest", "mountain", "visit nepal", "tourist", "annapurna", "lumbini"],
    "crime":              ["arrested", "police", "murder", "theft", "fraud", "corruption", "crime", "rape", "smuggling"],
    "foreign-employment": ["foreign employment", "labour", "migration", "qatar", "malaysia", "gulf", "remittance", "migrant worker"],
    "load-shedding":      ["electricity", "nea", "load shedding", "power cut", "energy", "hydropower"],
    "earthquake":         ["earthquake", "tremor", "richter", "seismic", "aftershock"],
    "weather":            ["rain", "monsoon", "flood", "landslide", "weather", "temperature", "snowfall", "heatwave"],
    "culture":            ["culture", "tradition", "heritage", "temple", "dashain", "tihar", "holi", "newari", "ritual"],
    "opinion":            ["opinion", "editorial", "commentary", "analysis", "viewpoint", "column"],
    "agriculture":        ["farmer", "agriculture", "paddy", "crop", "harvest", "fertilizer", "irrigation"],
    "environment":        ["pollution", "climate", "environment", "wildlife", "forest", "deforestation", "conservation"],
}

def translate_to_nepali(text: str) -> str:
    try:
        return GoogleTranslator(source='en', target='ne').translate(text)
    except Exception:
        return ""

def extractive_summary(text: str, sentence_count: int = 3) -> str:
    try:
        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        stemmer = Stemmer("english")
        summarizer = LsaSummarizer(stemmer)
        summarizer.stop_words = get_stop_words("english")
        sentences = summarizer(parser.document, sentence_count)
        return " ".join(str(s) for s in sentences)
    except Exception:
        return text[:300]

HIGHLIGHT_STARTERS = (
    "according to",
    "sources said",
    "sources say",
    "experts believe",
    "experts said",
    "officials said",
    "officials say",
    "reports suggest",
    "reports say",
    "analysts say",
)
QUOTE_CHARS = ('"', "\u201c", "\u201d", "\u2018", "\u2019")


def generate_story_json(title: str, summary: str, body: str) -> list:
    """Convert an article into a structured JSON story array.

    Block types:
      - heading    : the title, always first.
      - paragraph  : plain prose paragraph.
      - highlight  : summary lead-in or paragraphs starting with reporter
                     phrases ("According to", "Sources said", ...).
      - quote      : short paragraphs (<40 chars) or paragraphs containing
                     any kind of quotation mark.

    Pure string-level logic — no AI / network calls.
    """
    blocks: list = []
    title = (title or "").strip()
    if title:
        blocks.append({"type": "heading", "text": title})

    summary = (summary or "").strip()
    if summary:
        blocks.append({"type": "highlight", "text": summary})

    paragraphs = [p.strip() for p in (body or "").split("\n\n") if p.strip()]
    for p in paragraphs:
        low = p.lower()
        if len(p) < 40 or any(q in p for q in QUOTE_CHARS):
            btype = "quote"
        elif any(low.startswith(k) for k in HIGHLIGHT_STARTERS):
            btype = "highlight"
        else:
            btype = "paragraph"
        blocks.append({"type": btype, "text": p})

    return blocks


def generate_slug(title: str) -> str:
    """Turn a title into a URL-safe slug.

    1) lowercase
    2) keep only alphanumerics and hyphens (spaces become hyphens)
    3) collapse repeated hyphens
    4) max 60 characters
    5) trim leading/trailing hyphens

    Non-ASCII scripts (e.g. Devanagari) are stripped; for Nepali feeds this
    function is called on the translated English title.
    """
    if not title:
        return ""
    s = title.lower()
    s = re.sub(r"\s+", "-", s)          # spaces -> hyphens
    s = re.sub(r"[^a-z0-9-]", "", s)    # drop everything else
    s = re.sub(r"-+", "-", s)           # collapse repeats
    s = s[:60]
    return s.strip("-")


def detect_category(title: str, body: str) -> str:
    text = (title + " " + body).lower()
    scores = {cat: 0 for cat in KEYWORDS}
    for cat, words in KEYWORDS.items():
        for word in words:
            if word in text:
                scores[cat] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"

async def summarize_article(title: str, body: str, source: str, lang: str) -> dict:
    body = body[:2000]

    # Detect original language of the title. If it's not English, treat the
    # original as Nepali: keep it for title_ne and translate to English so all
    # downstream logic (categorisation, summarisation, tags) works in English.
    title_ne_override: str | None = None
    body_ne_cached: str | None = None  # set when the original body is Nepali
    try:
        detected = detect(title)
        if detected != "en":
            title_ne_override = title
            body_ne_cached = body  # preserve original Nepali body for story_ne
            try:
                translated_title = await asyncio.to_thread(
                    lambda: GoogleTranslator(source="ne", target="en").translate(title)
                )
                if translated_title:
                    title = translated_title
            except Exception:
                pass
            # Translate the body to English too so the extractive summary,
            # meta_desc, tags, and category detection all operate on English.
            if body:
                try:
                    translated_body = await asyncio.to_thread(
                        lambda: GoogleTranslator(source="ne", target="en").translate(body)
                    )
                    if translated_body:
                        body = translated_body
                except Exception:
                    pass
    except Exception:
        pass

    text = f"{title}. {body}"

    try:
        summary_en = await asyncio.to_thread(extractive_summary, text)
        if title_ne_override is not None:
            title_ne = title_ne_override
        else:
            title_ne = await asyncio.to_thread(translate_to_nepali, title[:200])
        summary_ne = await asyncio.to_thread(translate_to_nepali, summary_en[:500])

        category_slug = detect_category(title, body)
        tags = [w.lower() for w in title.split() if len(w) > 4][:5]

        # Build Nepali body for story_ne with a SINGLE translation call:
        # - If original was Nepali, reuse it.
        # - Otherwise, translate the (English) body once.
        if body_ne_cached is not None:
            body_ne = body_ne_cached
        else:
            body_ne = await asyncio.to_thread(translate_to_nepali, body)

        story_en = generate_story_json(title, summary_en, body)
        story_ne = generate_story_json(title_ne, summary_ne, body_ne or "")

        return {
            "slug":             generate_slug(title),
            "title":            title,
            "title_ne":         title_ne,
            "summary_en":       summary_en,
            "summary_ne":       summary_ne,
            "meta_desc":        summary_en[:160],
            "meta_desc_ne":     summary_ne[:160],
            "tags":             tags,
            "category":         category_slug,
            "category_name_en": category_slug.replace("-", " ").title(),
            "category_name_ne": CATEGORY_NE.get(category_slug, "अन्य"),
            "story_en":         story_en,
            "story_ne":         story_ne,
        }

    except Exception as e:
        print(f"Summarization failed for {title}: {e}")
        return {
            "slug":             generate_slug(title),
            "title":            title,
            "title_ne":         title_ne_override or "",
            "summary_en":       "",
            "summary_ne":       "",
            "meta_desc":        title[:160],
            "meta_desc_ne":     "",
            "tags":             [],
            "category":         "other",
            "category_name_en": "Other",
            "category_name_ne": "अन्य",
            "story_en":         [],
            "story_ne":         [],
        }