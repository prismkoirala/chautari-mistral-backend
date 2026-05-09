"""
Article Synthesizer - Uses Ollama Mistral to create unique articles.

Takes 5-10 scraped articles about the same news topic and synthesizes them
into ONE completely original article with unique writing (not just summary).
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

logger = logging.getLogger(__name__)

# Default Ollama model to use
DEFAULT_MODEL = "mistral"
# Ollama host (default: localhost)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


class SynthesisResult:
    """Result of article synthesis."""
    
    def __init__(
        self,
        headline: str,
        content: List[Dict[str, Any]],
        key_insights: List[str],
        why_it_matters: str,
        category: str = "other",
        tags: Optional[List[str]] = None,
    ):
        self.headline = headline
        self.content = content  # Structured content blocks
        self.key_insights = key_insights
        self.why_it_matters = why_it_matters
        self.category = category
        self.tags = tags or []

    @property
    def body(self) -> str:
        """Generate plain text body from content blocks for backward compatibility."""
        text_parts = []
        for block in self.content:
            if block.get("type") == "paragraph":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "heading":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "bold_text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "quote":
                text_parts.append(block.get("text", ""))
        return "\n\n".join(text_parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "headline": self.headline,
            "content": self.content,
            "body": self.body,
            "key_insights": self.key_insights,
            "why_it_matters": self.why_it_matters,
            "category": self.category,
            "tags": self.tags,
        }


class ArticleSynthesizer:
    """Synthesizes multiple news reports into one unique article using Ollama."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str = OLLAMA_HOST):
        self.model = model
        self.host = host
        self.logger = logging.getLogger(__name__)
        self._ollama_ready: Optional[bool] = None
        self._check_ollama()

    def _check_ollama(self, force: bool = False) -> bool:
        """Check if Ollama is available and the model is pulled. Cached."""
        if not OLLAMA_AVAILABLE:
            self.logger.error("ollama package not installed. Run: pip install ollama")
            self._ollama_ready = False
            return False

        if self._ollama_ready is not None and not force:
            return self._ollama_ready

        try:
            os.environ["OLLAMA_HOST"] = self.host
            ollama.list()
            self._ollama_ready = True
        except Exception as exc:
            self.logger.error(
                "Ollama not available at %s. Make sure Ollama is running: %s",
                self.host, exc
            )
            self._ollama_ready = False
        return self._ollama_ready

    def _build_synthesis_prompt(self, articles: List[Dict[str, str]]) -> str:
        """
        Build the synthesis prompt for Ollama.
        
        Args:
            articles: List of articles with 'title', 'source', 'text' keys
        """
        prompt_parts = [
            "You are a professional Nepali journalist. Synthesize the following news reports into ONE unique, original article.",
            "",
            "INSTRUCTIONS:",
            "1. Do NOT copy sentences directly from the sources - write entirely new content",
            "2. Combine facts from multiple sources and add your own analysis",
            "3. Make the article 60% original writing - not just a summary",
            "4. Include: WHY this news matters to Nepal and its people",
            "5. Write in a professional journalism style suitable for a news website",
            "6. Article length: 400-600 words",
            "",
            "SOURCE ARTICLES:",
            "",
        ]
        
        for i, article in enumerate(articles, 1):
            prompt_parts.append(f"--- Source {i}: {article.get('source', 'Unknown')} ---")
            prompt_parts.append(f"Title: {article.get('title', '')}")
            prompt_parts.append(f"Content: {article.get('text', '')[:800]}...")
            prompt_parts.append("")
        
        prompt_parts.extend([
            "OUTPUT FORMAT (JSON):",
            "{",
            '  "headline": "Compelling headline (max 100 chars)",',
            '  "content": [',
            '    {"type": "heading", "text": "Subheading for section 1"},',
            '    {"type": "paragraph", "text": "Opening paragraph introducing the story context..."},',
            '    {"type": "bold_text", "text": "Key fact or important statement"},',
            '    {"type": "paragraph", "text": "Main body paragraph with details..."},',
            '    {"type": "quote", "text": "Notable quote or statement from the story", "attribution": "optional source"},',
            '    {"type": "paragraph", "text": "Another paragraph covering different angle..."},',
            '    {"type": "heading", "text": "Impact and Significance"},',
            '    {"type": "paragraph", "text": "Paragraph about broader implications..."}',
            '  ],',
            '  "key_insights": ["3-5 bullet points of key facts/insights"],',
            '  "why_it_matters": "2-3 sentences explaining significance for Nepal",',
            '  "suggested_category": "One of: politics, business, sports, technology, world, health, education, environment, entertainment, other",',
            '  "keywords": ["5-8 relevant keywords for SEO"]',
            "}",
            "",
            "CONTENT BLOCK TYPES (use to create rich, structured article):",
            "- heading: Section subheadings (2-4 per article)",
            "- paragraph: Main text blocks (4-6 paragraphs minimum)",
            "- bold_text: Important facts, statistics, or key statements to emphasize",
            "- quote: Notable quotes or statements from involved parties",
            "",
            "IMPORTANT:",
            "1. Create 6-10 content blocks total with varied types for visual interest.",
            "2. Include at least 2 headings to break up the content.",
            "3. Use bold_text for key facts, numbers, or impactful statements.",
            "4. Total word count across all blocks: 400-600 words.",
            "5. Do NOT use markdown formatting (**bold**, ## heading) - use the content block types instead.",
            "6. IMPORTANT: When writing text that contains quotes (like dialogue), escape them with backslash: \"He said \"Hello\" to me\"",
        ])
        
        return "\n".join(prompt_parts)

    def _clean_for_json(self, text: str) -> str:
        """Aggressively clean text for JSON compatibility."""
        import unicodedata
        
        # Remove control chars (0-31 except \t, \n, \r)
        result = []
        for ch in text:
            code = ord(ch)
            if code < 32:
                if code in (9, 10, 13):  # tab, newline, carriage return
                    result.append(ch)
                # skip other control chars
            elif code == 127:  # DEL
                continue
            else:
                result.append(ch)
        
        text = ''.join(result)
        
        # Remove zero-width and special unicode
        text = text.replace('\u200b', '').replace('\ufeff', '').replace('\xa0', ' ')
        text = text.replace('\u200e', '').replace('\u200f', '')  # LRM, RLM
        text = text.replace('\u2028', '\n').replace('\u2029', '\n')  # line/para sep
        
        # Normalize unicode (decompose accents, etc)
        text = unicodedata.normalize('NFKC', text)
        
        return text

    def _clean_invalid_escapes(self, text: str) -> str:
        """
        Clean invalid escape sequences that LLMs often generate.

        Two failure modes we have to handle:

        1. Backslash before a STRUCTURAL quote, e.g. ``{\"type": "heading"}``.
           The opening `"` of a JSON key/value is not inside a string, so the
           backslash is bogus and must be dropped. Naïvely treating ``\"``
           as "always a valid escape" leaves the JSON unparseable.
        2. Backslash before a non-escape char inside a string, e.g.
           ``"He said \\hi"`` -> drop the backslash, keep the char.

        We run a tiny state machine that knows whether the cursor is inside a
        JSON string literal so we can apply the right rule in each region.
        """
        result = []
        i = 0
        in_string = False
        # Escapes that are valid INSIDE a JSON string.
        valid_in_string = set('"\\/bfnrtu')

        while i < len(text):
            ch = text[i]

            if not in_string:
                # Strip stray backslash before a structural quote: \"  ->  "
                if ch == '\\' and i + 1 < len(text) and text[i + 1] == '"':
                    result.append('"')
                    in_string = True
                    i += 2
                    continue
                if ch == '"':
                    in_string = True
                    result.append(ch)
                    i += 1
                    continue
                # Drop any other stray backslash that appears between tokens.
                if ch == '\\':
                    i += 1
                    continue
                result.append(ch)
                i += 1
                continue

            # in_string == True
            if ch == '\\' and i + 1 < len(text):
                nxt = text[i + 1]
                if nxt in valid_in_string:
                    # Preserve real escapes (including \" inside the string).
                    result.append(ch)
                    result.append(nxt)
                    i += 2
                    continue
                # Invalid in-string escape: drop the backslash, keep the char.
                result.append(nxt)
                i += 2
                continue

            if ch == '"':
                in_string = False
                result.append(ch)
                i += 1
                continue

            result.append(ch)
            i += 1

        return ''.join(result)

    def _fix_json_quotes(self, text: str) -> str:
        """
        Fix unescaped quotes inside JSON string values.
        
        LLMs often generate JSON like: {"text": "He said "hello" to me"}
        This needs to become: {"text": "He said \"hello\" to me"}
        """
        result = []
        i = 0
        in_string = False
        escape_next = False
        
        while i < len(text):
            ch = text[i]
            
            if escape_next:
                result.append(ch)
                escape_next = False
                i += 1
                continue
            
            if ch == '\\' and i + 1 < len(text):
                # Check if this is an escape sequence
                next_ch = text[i + 1]
                if next_ch in '"\\nrtbf':
                    result.append(ch)
                    escape_next = True
                    i += 1
                    continue
            
            if ch == '"':
                if not in_string:
                    # Starting a string
                    in_string = True
                    result.append(ch)
                else:
                    # Check if this quote is followed by structural chars (ends the string)
                    # or is inside the string (needs escaping)
                    j = i + 1
                    # Skip whitespace
                    while j < len(text) and text[j] in ' \t\n\r':
                        j += 1
                    
                    if j < len(text) and text[j] in ',:}]}':
                        # This quote ends the string
                        in_string = False
                        result.append(ch)
                    else:
                        # This quote is inside the string value, escape it
                        result.append('\\"')
            else:
                result.append(ch)
            
            i += 1
        
        return ''.join(result)

    def _fix_unquoted_keys(self, text: str) -> str:
        """
        Fix unquoted property names in JSON.
        
        LLMs often generate JSON like: {key: "value"} or {type: "quote", text: "...", quote_attribution: "..."}
        This needs to become: {"key": "value"} with quoted property names.
        """
        import re
        
        # Pattern to match unquoted keys followed by colon
        # Matches: word characters, possibly with underscores, followed by whitespace and colon
        pattern = r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)(\s*:)'
        
        def replace_key(match):
            prefix = match.group(1)  # { or , with optional whitespace
            key = match.group(2)     # the unquoted key
            suffix = match.group(3)  # whitespace and colon
            return f'{prefix}"{key}"{suffix}'
        
        # Apply the fix
        result = re.sub(pattern, replace_key, text)
        return result

    def _clean_body_text(self, body: str) -> str:
        """Clean body text - remove source citations, markdown headings, metadata."""
        lines = body.split('\n')
        cleaned_lines = []
        
        skip_patterns = [
            r'^\s*#{1,3}\s+',  # Markdown headings
            r'^\s*\*\*Suggested category\*\*',
            r'^\s*\*\*Keywords\*\*',
            r'^\s*Suggested category:',
            r'^\s*Keywords:',
            r'^\s*\*\*Why it matters\*\*',
            r'^\s*Why it matters:',
        ]
        
        for line in lines:
            # Skip lines matching metadata patterns
            skip = False
            for pattern in skip_patterns:
                if re.search(pattern, line, re.IGNORECASE):
                    skip = True
                    break
            if skip:
                continue
            
            # Remove source citations like (Source 1), (Source 3, 5)
            line = re.sub(r'\s*\(Source \d+(?:,\s*\d+)*\)', '', line)
            
            # Skip empty lines or lines that are just "**"
            if line.strip() and not line.strip() == '**':
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines).strip()

    def _body_to_content_blocks(self, body: str) -> List[Dict[str, Any]]:
        """Convert plain body text to structured content blocks."""
        blocks = []
        paragraphs = []
        current_para = []
        
        for line in body.split('\n'):
            line = line.strip()
            if line:
                current_para.append(line)
            else:
                if current_para:
                    paragraphs.append(' '.join(current_para))
                    current_para = []
        if current_para:
            paragraphs.append(' '.join(current_para))
        
        for i, para in enumerate(paragraphs):
            if not para.strip():
                continue
            # First paragraph is opening
            if i == 1 and len(para) < 100:
                blocks.append({"type": "heading", "text": para})
            else:
                blocks.append({"type": "paragraph", "text": para.strip()})
        
        return blocks

    def _clean_content_blocks(self, content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean and validate content blocks."""
        cleaned = []
        valid_types = {"paragraph", "heading", "bold_text", "quote", "related_external", "related_internal"}
        
        for block in content:
            if not isinstance(block, dict):
                continue
            
            block_type = block.get("type", "paragraph")
            text = block.get("text", "").strip()
            
            # Skip empty blocks
            if not text and block_type not in {"related_external", "related_internal"}:
                continue
            
            # Clean text
            if text:
                # Remove markdown bold/italic
                text = re.sub(r'\*\*', '', text)
                text = re.sub(r'\*', '', text)
                # Remove markdown headings
                text = re.sub(r'^#+\s*', '', text)
                # Remove source citations
                text = re.sub(r'\s*\(Source \d+(?:,\s*\d+)*\)', '', text)
            
            cleaned_block = {
                "type": block_type if block_type in valid_types else "paragraph",
                "text": text,
            }
            
            # Preserve attribution for quotes
            if block_type == "quote" and block.get("attribution"):
                cleaned_block["attribution"] = block["attribution"]
            
            # Preserve links for related blocks
            if block_type in {"related_external", "related_internal"} and block.get("links"):
                cleaned_block["links"] = block["links"]
            if block.get("title"):
                cleaned_block["title"] = block["title"]
            
            cleaned.append(cleaned_block)
        
        return cleaned

    def _detect_category(self, body: str, headline: str) -> str:
        """Detect category from content if AI didn't provide valid one."""
        text = (headline + " " + body).lower()
        
        keywords = {
            "politics": ["government", "minister", "parliament", "election", "party", "minister", "mp", "law", "policy", "cabinet", "pm", "prime minister"],
            "business": ["economy", "trade", "market", "investment", "company", "stock", "bank", "finance", "gdp", "rupee", "industry"],
            "sports": ["cricket", "football", "ipl", "team", "match", "player", "tournament", "game", "victory", "win", "olympic", "fifa"],
            "technology": ["digital", "internet", "software", "ai", "tech", "app", "website", "cyber", "computer", "mobile", "5g", "satellite"],
            "world": ["international", "india", "china", "us", "america", "global", "foreign", "diplomatic", "embassy", "nations", "bilateral"],
            "health": ["hospital", "doctor", "medical", "health", "disease", "covid", "vaccine", "medicine", "patient", "treatment"],
            "education": ["school", "college", "university", "student", "exam", "education", "teacher", "campus", "learning", "scholarship"],
            "environment": ["climate", "pollution", "forest", "river", "environment", "earthquake", "flood", "disaster", "conservation", "green"],
            "entertainment": ["movie", "film", "actor", "music", "celebrity", "bollywood", "hollywood", "concert", "festival", "art", "culture"],
        }
        
        scores = {}
        for cat, words in keywords.items():
            scores[cat] = sum(1 for w in words if w in text)
        
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "other"

    def _extract_json_from_text(self, text: str) -> Optional[str]:
        """Extract JSON object from text."""
        # Strategy 1: Look for markdown code blocks
        for pattern in [r'```json\s*\{', r'```\s*\{']:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                start = match.start()
                # Find closing ```
                end = text.find('```', match.end())
                if end > start:
                    return text[match.end()-1:end].strip()
        
        # Strategy 2: Find first { and matching }
        start = text.find('{')
        if start < 0:
            return None
        
        # Use simple brace counting
        depth = 0
        in_string = False
        escape = False
        
        for i, ch in enumerate(text[start:], start):
            if escape:
                escape = False
                continue
            if ch == '\\':
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                continue
            if not in_string:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        return text[start:i+1]
        
        return None

    def _parse_synthesis_output(self, output: str) -> Optional[SynthesisResult]:
        """Parse JSON output from Ollama into SynthesisResult."""
        # Ensure output is a string (it might be a list from Ollama response)
        if isinstance(output, list):
            output = ' '.join(str(item) for item in output)
        if not output or not str(output).strip():
            self.logger.error("Empty output from Ollama")
            return None
        output = str(output)
        
        # Aggressive cleaning first
        cleaned = self._clean_for_json(output)
        
        try:
            # Extract JSON
            json_str = self._extract_json_from_text(cleaned)
            
            if not json_str:
                self.logger.warning("No JSON in output, falling back to plain-text parsing")
                self.logger.info("Cleaned output: %s", cleaned[:500])
                return self._parse_plain_text_output(cleaned)
            
            # Clean invalid escapes first, then fix unescaped quotes and unquoted keys
            json_str = self._clean_invalid_escapes(json_str)
            json_str = self._fix_unquoted_keys(json_str)
            json_str = self._fix_json_quotes(json_str)
            
            # Parse with strict=False to allow more lenient parsing
            try:
                data = json.loads(json_str, strict=False)
            except json.JSONDecodeError:
                # Try one more aggressive clean on just the JSON string
                json_str = self._clean_for_json(json_str)
                json_str = self._clean_invalid_escapes(json_str)
                json_str = self._fix_unquoted_keys(json_str)
                json_str = self._fix_json_quotes(json_str)
                data = json.loads(json_str, strict=False)
            
            # Get structured content (new format) or convert body (old format)
            content = data.get("content", [])
            if not content and data.get("body"):
                # Fallback: convert old body format to content blocks
                body = self._clean_body_text(data.get("body", ""))
                content = self._body_to_content_blocks(body)
            
            # Clean content blocks
            content = self._clean_content_blocks(content)
            
            # Get plain text for category detection
            plain_text = " ".join([b.get("text", "") for b in content])
            
            # Get category - use suggested_category if valid, otherwise detect
            category = data.get("suggested_category", "other")
            valid_categories = [
                "politics", "business", "sports", "technology", "world", 
                "health", "education", "environment", "entertainment"
            ]
            if category not in valid_categories:
                category = self._detect_category(plain_text, data.get("headline", ""))
            
            return SynthesisResult(
                headline=data.get("headline", "Untitled"),
                content=content,
                key_insights=data.get("key_insights", []),
                why_it_matters=data.get("why_it_matters", ""),
                category=category,
                tags=data.get("keywords", []),
            )
        except json.JSONDecodeError as exc:
            self.logger.error("Failed to parse synthesis JSON: %s", exc)
            # Find where the error is
            import re as re_module
            match = re_module.search(r'line (\d+) column (\d+)', str(exc))
            if match:
                line_num = int(match.group(1))
                # Show context around error
                lines = json_str.split('\n') if 'json_str' in dir() else cleaned.split('\n')
                if line_num <= len(lines):
                    self.logger.info("Error at line %d: %s", line_num, lines[line_num-1][:200])
            # Last-ditch: salvage as plain text
            return self._parse_plain_text_output(cleaned)
        except Exception as exc:
            self.logger.error("Error parsing synthesis output: %s", exc)
            return self._parse_plain_text_output(cleaned)

    def _parse_plain_text_output(self, text: str) -> Optional[SynthesisResult]:
        """
        Salvage a synthesis result when the model returns prose instead of JSON.

        Recognises lines like ``Title: ...``, ``Subheading for section N: ...``,
        ``Key insights: ...``, ``Why it matters: ...`` and treats remaining
        prose as paragraphs.
        """
        if not text or not text.strip():
            return None

        headline = "Untitled"
        why_it_matters = ""
        key_insights: List[str] = []
        content: List[Dict[str, Any]] = []

        # Split into logical lines / paragraphs
        # Use blank-line separation for paragraphs but also handle inline labels.
        raw_lines = [ln.strip() for ln in text.splitlines()]

        i = 0
        current_para: List[str] = []

        def flush_para():
            if current_para:
                para = " ".join(current_para).strip()
                if para:
                    content.append({"type": "paragraph", "text": para})
                current_para.clear()

        title_re = re.compile(r'^(?:title|headline)\s*[:\-]\s*(.+)$', re.IGNORECASE)
        subheading_re = re.compile(
            r'^(?:sub-?heading(?:\s+for\s+section\s*\d+)?|section\s*\d+|heading)\s*[:\-]\s*(.+)$',
            re.IGNORECASE,
        )
        why_re = re.compile(r'^why\s+(?:it\s+)?matters\s*[:\-]\s*(.+)$', re.IGNORECASE)
        insights_re = re.compile(r'^key\s+insights?\s*[:\-]\s*(.*)$', re.IGNORECASE)
        bullet_re = re.compile(r'^[\-\*\u2022]\s*(.+)$')
        category_re = re.compile(r'^(?:suggested\s+category|category)\s*[:\-]\s*(.+)$', re.IGNORECASE)
        keywords_re = re.compile(r'^keywords?\s*[:\-]\s*(.+)$', re.IGNORECASE)

        suggested_category = "other"
        keywords: List[str] = []
        collecting_insights = False

        while i < len(raw_lines):
            line = raw_lines[i]

            if not line:
                flush_para()
                collecting_insights = False
                i += 1
                continue

            if collecting_insights:
                m = bullet_re.match(line)
                if m:
                    key_insights.append(m.group(1).strip())
                    i += 1
                    continue
                collecting_insights = False

            m = title_re.match(line)
            if m:
                flush_para()
                headline = m.group(1).strip().strip('"').strip("'")[:200]
                i += 1
                continue

            m = subheading_re.match(line)
            if m:
                flush_para()
                heading_text = m.group(1).strip()
                if heading_text:
                    content.append({"type": "heading", "text": heading_text})
                i += 1
                continue

            m = why_re.match(line)
            if m:
                flush_para()
                why_it_matters = m.group(1).strip()
                i += 1
                continue

            m = insights_re.match(line)
            if m:
                flush_para()
                rest = m.group(1).strip()
                if rest:
                    key_insights.append(rest)
                collecting_insights = True
                i += 1
                continue

            m = category_re.match(line)
            if m:
                suggested_category = m.group(1).strip().lower().split()[0] if m.group(1).strip() else "other"
                i += 1
                continue

            m = keywords_re.match(line)
            if m:
                keywords = [k.strip() for k in re.split(r'[,;]', m.group(1)) if k.strip()]
                i += 1
                continue

            # Strip source citations
            line = re.sub(r'\s*\(Source \d+(?:,\s*\d+)*\)', '', line)
            current_para.append(line)
            i += 1

        flush_para()

        content = self._clean_content_blocks(content)

        if not content:
            self.logger.error("Plain-text fallback produced no content")
            return None

        plain_text = " ".join(b.get("text", "") for b in content)
        valid_categories = {
            "politics", "business", "sports", "technology", "world",
            "health", "education", "environment", "entertainment",
        }
        category = suggested_category if suggested_category in valid_categories \
            else self._detect_category(plain_text, headline)

        self.logger.info("Recovered synthesis via plain-text fallback: %s", headline[:80])
        return SynthesisResult(
            headline=headline,
            content=content,
            key_insights=key_insights,
            why_it_matters=why_it_matters,
            category=category,
            tags=keywords,
        )

    def synthesize(
        self,
        articles: List[Dict[str, str]],
        timeout: int = 120
    ) -> Optional[SynthesisResult]:
        """
        Synthesize multiple articles into one unique article.
        
        Args:
            articles: List of articles, each with 'title', 'source', 'text'
            timeout: Request timeout in seconds
            
        Returns:
            SynthesisResult with headline, body, insights, etc.
        """
        if not OLLAMA_AVAILABLE:
            self.logger.error("Cannot synthesize: ollama package not installed")
            return None
            
        if len(articles) < 2:
            self.logger.warning("Need at least 2 articles to synthesize, got %d", len(articles))
            return None

        if not self._check_ollama():
            return None

        prompt = self._build_synthesis_prompt(articles)
        
        try:
            self.logger.info("Synthesizing %d articles using Ollama/%s", len(articles), self.model)
            
            # Set Ollama host
            os.environ["OLLAMA_HOST"] = self.host
            
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                format="json",  # Constrain model to emit valid JSON
                options={
                    "temperature": 0.7,
                    "num_predict": 2000,
                },
            )
            
            output = response.get("response", "")
            
            if not output:
                self.logger.error("Ollama returned empty response")
                return None
            
            result = self._parse_synthesis_output(output)
            
            if result:
                self.logger.info("Synthesis complete: %s", result.headline[:80])
                return result
            else:
                self.logger.error("Failed to parse synthesis result")
                return None
                
        except Exception as exc:
            self.logger.error("Synthesis failed: %s", exc)
            return None


# Module-level convenience function
_synthesizer = ArticleSynthesizer()


def synthesize_articles(
    articles: List[Dict[str, str]],
    model: str = DEFAULT_MODEL
) -> Optional[SynthesisResult]:
    """
    Synthesize multiple articles into one unique article.
    
    Args:
        articles: List of articles with 'title', 'source', 'text'
        model: Ollama model to use
        
    Returns:
        SynthesisResult or None if failed
    """
    synthesizer = ArticleSynthesizer(model=model)
    return synthesizer.synthesize(articles)
