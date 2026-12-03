"""Word-boundary-aware sequence matching and side-by-side HTML highlighting."""

from dataclasses import dataclass
from difflib import SequenceMatcher
import html
import re


@dataclass
class HighlightResult:
    """Highlighted HTML representations and matched passage summaries for a pair."""

    html_a: str
    html_b: str
    matched_passages: list[str]
    matched_word_count: int


def _tokenize_with_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Return lowercase word tokens and their (start, end) character spans in text."""
    words: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"\b\w+\b", text):
        words.append(match.group(0).lower())
        spans.append((match.start(), match.end()))
    return words, spans


def _render_highlighted_html(
    text: str,
    spans: list[tuple[int, int]],
    highlight_ranges: list[tuple[int, int]],
) -> str:
    """Render HTML-escaped text with <mark> tags around matched token ranges."""
    if not highlight_ranges:
        return html.escape(text).replace("\n", "<br>")

    # Convert token index ranges to character ranges and merge overlaps
    char_ranges: list[tuple[int, int]] = []
    for start_tok, end_tok in highlight_ranges:
        if start_tok < end_tok and end_tok <= len(spans):
            char_start = spans[start_tok][0]
            char_end = spans[end_tok - 1][1]
            char_ranges.append((char_start, char_end))

    char_ranges.sort()
    merged: list[tuple[int, int]] = []
    for cs, ce in char_ranges:
        if merged and cs <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
        else:
            merged.append((cs, ce))

    parts: list[str] = []
    cursor = 0
    for cs, ce in merged:
        if cursor < cs:
            parts.append(html.escape(text[cursor:cs]))
        parts.append(
            '<mark class="ag-match">'
            '<span class="ag-sr-only">Matched passage: </span>'
            f"{html.escape(text[cs:ce])}"
            '<span class="ag-sr-only"> (end of match)</span>'
            "</mark>"
        )
        cursor = ce
    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return "".join(parts).replace("\n", "<br>")


def highlight_matching_passages(
    text_a: str,
    text_b: str,
    min_match_words: int = 5,
) -> HighlightResult:
    """Identify shared passages between two texts and return highlighted HTML."""
    words_a, spans_a = _tokenize_with_spans(text_a)
    words_b, spans_b = _tokenize_with_spans(text_b)

    matcher = SequenceMatcher(None, words_a, words_b, autojunk=False)
    blocks = [
        block for block in matcher.get_matching_blocks() if block.size >= min_match_words
    ]

    ranges_a = [(b.a, b.a + b.size) for b in blocks]
    ranges_b = [(b.b, b.b + b.size) for b in blocks]

    matched_passages: list[str] = []
    matched_word_count = 0
    seen: set[str] = set()
    for b in blocks:
        matched_word_count += b.size
        cs = spans_a[b.a][0]
        ce = spans_a[b.a + b.size - 1][1]
        snippet = re.sub(r"\s+", " ", text_a[cs:ce]).strip()
        if snippet and snippet not in seen:
            seen.add(snippet)
            matched_passages.append(snippet)

    html_a = _render_highlighted_html(text_a, spans_a, ranges_a)
    html_b = _render_highlighted_html(text_b, spans_b, ranges_b)

    return HighlightResult(
        html_a=html_a,
        html_b=html_b,
        matched_passages=matched_passages,
        matched_word_count=matched_word_count,
    )
