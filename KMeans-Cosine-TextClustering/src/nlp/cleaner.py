"""Stage 2: Noise, URL, mention, emoji, digit, and punctuation cleaning."""

from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#([\w\u0600-\u06ff\u200c]+)")

# English (0-9), Persian (۰-۹), and Arabic-Indic (٠-٩) digits
DIGITS_RE = re.compile(r"[0-9\u06f0-\u06f9\u0660-\u0669]+")

# Keep only Persian/Arabic letters, English letters, ZWNJ, and whitespace
# Everything else (punctuation, emojis, symbols) is replaced by space
NON_WORD_RE = re.compile(r"[^\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06ccA-Za-z\u200c\s]+")

# Explicit punctuation/symbol fallback for any remaining Unicode punctuation/symbol
WHITESPACE_RE = re.compile(r"\s+")
EDGE_ZWNJ_RE = re.compile(r"(?:(?<=\s)\u200c+|\u200c+(?=\s)|^\u200c+|\u200c+$)")


def _strip_unicode_symbols_and_punct(text: str) -> str:
    cleaned_chars: list[str] = []
    for ch in text:
        if ch == "\u200c" or ch.isspace():
            cleaned_chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):  # Punctuation or Symbol (including emojis)
            cleaned_chars.append(" ")
        else:
            cleaned_chars.append(ch)
    return "".join(cleaned_chars)


def clean_text(text: str) -> str:
    """Apply Stage 2 noise cleaning to normalized text.

    Steps:
    1. Remove URLs, email addresses, and @mentions.
    2. Convert #hashtag_words into clean space-separated words.
    3. Remove English, Persian, and Arabic digits.
    4. Strip emojis, symbols, and all Persian/English punctuation.
    5. Collapse extra whitespace and remove stray leading/trailing ZWNJs.
    """
    if not text:
        return ""

    cleaned = URL_RE.sub(" ", text)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)

    # Convert #some_tag -> some tag
    cleaned = HASHTAG_RE.sub(lambda m: m.group(1).replace("_", " "), cleaned)

    # Replace underscores globally (e.g., snake_case -> snake case)
    cleaned = cleaned.replace("_", " ")

    # Remove digits (English, Persian, Arabic)
    cleaned = DIGITS_RE.sub(" ", cleaned)

    # Strip remaining punctuation & symbols (including emojis)
    cleaned = _strip_unicode_symbols_and_punct(cleaned)
    cleaned = NON_WORD_RE.sub(" ", cleaned)

    # Remove stray ZWNJs attached to whitespace or boundaries
    cleaned = EDGE_ZWNJ_RE.sub("", cleaned)

    # Collapse whitespace
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
