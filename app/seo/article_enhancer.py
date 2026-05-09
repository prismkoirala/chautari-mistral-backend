"""
Article Enhancer - SEO optimization for AI-generated articles.

Analyzes keyword density, readability, heading structure, and generates
related keywords to improve search ranking potential.
"""

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# SEO targets
TARGET_KEYWORD_DENSITY = (1.5, 2.0)  # percentage
IDEAL_READABILITY_GRADE = 8  # Flesch-Kincaid grade level


class SEOAnalysis:
    """SEO analysis results for an article."""
    
    def __init__(
        self,
        keyword_density: Dict[str, float],
        readability_score: float,
        heading_structure: Dict[str, Any],
        content_quality_score: int,
        suggestions: List[str],
    ):
        self.keyword_density = keyword_density
        self.readability_score = readability_score
        self.heading_structure = heading_structure
        self.content_quality_score = content_quality_score
        self.suggestions = suggestions


class ArticleEnhancer:
    """Enhances articles for SEO with keyword analysis and structure optimization."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract potential keywords from text (nouns, proper nouns)."""
        # Simple keyword extraction: words > 4 chars, capitalized or frequent
        words = re.findall(r'\b[A-Za-z][a-zA-Z]{3,}\b', text)
        
        # Count frequency
        word_counts = {}
        for word in words:
            word_lower = word.lower()
            # Skip common stop words
            if word_lower in {
                'this', 'that', 'with', 'from', 'they', 'have', 'been',
                'were', 'said', 'each', 'which', 'their', 'time',
                'would', 'there', 'could', 'other', 'after', 'first',
                'these', 'about', 'people', 'years', 'those', 'while',
                'government', 'country', 'minister', 'reported', 'according',
                'official', 'officials', 'department', 'announced',
            }:
                continue
            word_counts[word_lower] = word_counts.get(word_lower, 0) + 1
        
        # Return top keywords by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        return [word for word, count in sorted_words[:15] if count >= 2]

    def _calculate_keyword_density(
        self, text: str, keywords: List[str]
    ) -> Dict[str, float]:
        """Calculate keyword density for each keyword."""
        word_count = len(text.split())
        if word_count == 0:
            return {}
        
        densities = {}
        text_lower = text.lower()
        
        for keyword in keywords[:10]:  # Top 10 keywords
            # Count occurrences (as whole word)
            pattern = r'\b' + re.escape(keyword) + r'\b'
            count = len(re.findall(pattern, text_lower))
            density = (count / word_count) * 100
            densities[keyword] = round(density, 2)
        
        return densities

    def _flesch_kincaid_grade(self, text: str) -> float:
        """
        Calculate Flesch-Kincaid Grade Level.
        Formula: 0.39 * (words/sentences) + 11.8 * (syllables/words) - 15.59
        """
        sentences = max(1, len(re.split(r'[.!?]+', text)))
        words = text.split()
        word_count = max(1, len(words))
        
        # Estimate syllables
        def count_syllables(word: str) -> int:
            word = word.lower().strip()
            if not word:
                return 0
            vowels = "aeiouy"
            syllable_count = 0
            prev_was_vowel = False
            for char in word:
                is_vowel = char in vowels
                if is_vowel and not prev_was_vowel:
                    syllable_count += 1
                prev_was_vowel = is_vowel
            if word.endswith('e'):
                syllable_count = max(1, syllable_count - 1)
            return max(1, syllable_count)
        
        total_syllables = sum(count_syllables(w) for w in words)
        
        grade = (
            0.39 * (word_count / sentences) +
            11.8 * (total_syllables / word_count) -
            15.59
        )
        return max(0, round(grade, 1))

    def _analyze_heading_structure(self, text: str) -> Dict[str, Any]:
        """Analyze H2/H3 heading structure."""
        h2_count = len(re.findall(r'\n##\s+', text))
        h3_count = len(re.findall(r'\n###\s+', text))
        
        # Also check for markdown-style headers in existing content
        has_proper_structure = h2_count >= 2
        
        return {
            "h2_count": h2_count,
            "h3_count": h3_count,
            "has_proper_structure": has_proper_structure,
            "needs_headings": not has_proper_structure,
        }

    def _calculate_quality_score(
        self,
        keyword_density: Dict[str, float],
        readability: float,
        heading_structure: Dict[str, Any],
        word_count: int,
    ) -> int:
        """
        Calculate overall content quality score (1-100).
        
        Factors:
        - Keyword density within target range (25 pts)
        - Readability appropriate (25 pts)
        - Heading structure (20 pts)
        - Content length (15 pts)
        - No keyword stuffing (15 pts)
        """
        score = 0
        
        # Keyword density (25 pts)
        avg_density = sum(keyword_density.values()) / max(1, len(keyword_density))
        if TARGET_KEYWORD_DENSITY[0] <= avg_density <= TARGET_KEYWORD_DENSITY[1]:
            score += 25
        elif avg_density < TARGET_KEYWORD_DENSITY[0]:
            score += int(15 * (avg_density / TARGET_KEYWORD_DENSITY[0]))
        else:
            score += max(0, 25 - int((avg_density - TARGET_KEYWORD_DENSITY[1]) * 5))
        
        # Readability (25 pts) - target grade 8-12
        if 6 <= readability <= 12:
            score += 25
        else:
            score += max(0, 25 - abs(readability - 8) * 3)
        
        # Heading structure (20 pts)
        if heading_structure["has_proper_structure"]:
            score += 20
        elif heading_structure["h2_count"] > 0:
            score += 10
        
        # Content length (15 pts) - ideal: 400-800 words
        if 400 <= word_count <= 800:
            score += 15
        elif word_count < 400:
            score += int(15 * (word_count / 400))
        else:
            score += max(0, 15 - (word_count - 800) / 50)
        
        # No keyword stuffing (15 pts) - penalize if any keyword > 3%
        max_density = max(keyword_density.values()) if keyword_density else 0
        if max_density <= 3.0:
            score += 15
        else:
            score += max(0, 15 - (max_density - 3) * 3)
        
        return max(1, min(100, int(score)))

    def _generate_suggestions(
        self,
        keyword_density: Dict[str, Any],
        heading_structure: Dict[str, Any],
        readability: float,
        word_count: int,
    ) -> List[str]:
        """Generate SEO improvement suggestions."""
        suggestions = []
        
        # Keyword suggestions
        avg_density = sum(keyword_density.values()) / max(1, len(keyword_density))
        if avg_density < TARGET_KEYWORD_DENSITY[0]:
            suggestions.append(
                f"Keyword density ({avg_density:.1f}%) is below target. "
                f"Aim for {TARGET_KEYWORD_DENSITY[0]}-{TARGET_KEYWORD_DENSITY[1]}%."
            )
        elif avg_density > TARGET_KEYWORD_DENSITY[1]:
            suggestions.append(
                f"Keyword density ({avg_density:.1f}%) is above target. "
                "Consider reducing keyword repetition."
            )
        
        # Heading suggestions
        if heading_structure["needs_headings"]:
            suggestions.append(
                "Add H2/H3 subheadings to improve structure and scannability."
            )
        
        # Readability suggestions
        if readability > 12:
            suggestions.append(
                f"Readability grade ({readability}) is high. "
                "Consider shorter sentences and simpler vocabulary."
            )
        elif readability < 6:
            suggestions.append(
                f"Readability grade ({readability}) is very low. "
                "Consider more complex sentence structures for credibility."
            )
        
        # Length suggestions
        if word_count < 300:
            suggestions.append(
                f"Article is short ({word_count} words). "
                "Consider expanding to 400+ words for better SEO."
            )
        elif word_count > 1000:
            suggestions.append(
                f"Article is long ({word_count} words). "
                "Consider breaking into multiple articles."
            )
        
        return suggestions

    def _add_subheadings(self, text: str, keywords: List[str]) -> str:
        """Add H2/H3 subheadings if missing."""
        paragraphs = text.split('\n\n')
        if len(paragraphs) < 3:
            return text
        
        enhanced = []
        # First paragraph stays as intro
        enhanced.append(paragraphs[0])
        
        # Add H2 after intro if missing
        if not text.startswith('## '):
            main_keyword = keywords[0] if keywords else "Key Points"
            enhanced.append(f"\n## What This Means for {main_keyword.title()}")
        
        # Add H3s for subsequent sections
        for i, para in enumerate(paragraphs[1:], 1):
            if i % 2 == 1 and i < len(paragraphs) - 1:
                # Insert H3 before every other paragraph
                section_keyword = keywords[i % len(keywords)] if keywords else "Analysis"
                enhanced.append(f"\n### {section_keyword.title()} Insights")
            enhanced.append(para)
        
        return '\n\n'.join(enhanced)

    def _expand_keywords(self, text: str, existing_keywords: List[str]) -> List[str]:
        """Generate 8-10 related keywords for SEO."""
        # Extract additional keywords from content
        all_keywords = self._extract_keywords(text)
        
        # Combine with existing, deduplicate
        combined = list(dict.fromkeys(existing_keywords + all_keywords))
        
        # Add Nepal-specific context keywords
        nepal_context = ["Nepal", "Nepali", "Kathmandu", "South Asia"]
        combined = list(dict.fromkeys(combined + nepal_context))
        
        return combined[:10]

    def analyze(self, headline: str, body: str) -> SEOAnalysis:
        """
        Perform full SEO analysis on article.
        
        Args:
            headline: Article headline
            body: Article body text
            
        Returns:
            SEOAnalysis with metrics and suggestions
        """
        full_text = f"{headline} {body}"
        keywords = self._extract_keywords(full_text)
        
        # Calculate metrics
        keyword_density = self._calculate_keyword_density(full_text, keywords)
        readability = self._flesch_kincaid_grade(body)
        heading_structure = self._analyze_heading_structure(body)
        word_count = len(body.split())
        
        quality_score = self._calculate_quality_score(
            keyword_density, readability, heading_structure, word_count
        )
        
        suggestions = self._generate_suggestions(
            keyword_density, heading_structure, readability, word_count
        )
        
        return SEOAnalysis(
            keyword_density=keyword_density,
            readability_score=readability,
            heading_structure=heading_structure,
            content_quality_score=quality_score,
            suggestions=suggestions,
        )

    def enhance(
        self,
        headline: str,
        body: str,
        existing_tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Enhance article for SEO.
        
        Args:
            headline: Original headline
            body: Original body
            existing_tags: Any existing tags/keywords
            
        Returns:
            Dict with enhanced_body, seo_keywords, quality_score, suggestions
        """
        self.logger.info("Enhancing article for SEO: %s", headline[:60])
        
        # Analyze current state
        analysis = self.analyze(headline, body)
        
        # Add subheadings if needed
        enhanced_body = body
        if analysis.heading_structure["needs_headings"]:
            keywords = list(analysis.keyword_density.keys())
            enhanced_body = self._add_subheadings(body, keywords)
        
        # Expand keywords
        seo_keywords = self._expand_keywords(
            enhanced_body, existing_tags or list(analysis.keyword_density.keys())
        )
        
        return {
            "enhanced_body": enhanced_body,
            "seo_keywords": seo_keywords,
            "keyword_density": analysis.keyword_density,
            "readability_score": analysis.readability_score,
            "content_quality_score": analysis.content_quality_score,
            "suggestions": analysis.suggestions,
            "heading_structure": analysis.heading_structure,
        }


# Module-level convenience function
_enhancer = ArticleEnhancer()


def enhance_article(
    headline: str,
    body: str,
    existing_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Enhance article for SEO with keyword analysis and structure optimization.
    
    Args:
        headline: Article headline
        body: Article body text
        existing_tags: Any existing tags/keywords
        
    Returns:
        Dict with enhanced content and SEO metrics
    """
    return _enhancer.enhance(headline, body, existing_tags)
