"""Stage 1: Persian & English text normalization."""

from __future__ import annotations

import re
import unicodedata

# Arabic -> Persian character unification map
CHAR_MAP: dict[str, str] = {
    "\u064a": "\u06cc",  # ي -> ی
    "\u0649": "\u06cc",  # ى -> ی
    "\u0626": "\u06cc",  # ئ -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u06c0": "\u0647",  # ۀ -> ه
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0622": "\u0627",  # آ -> ا (normalized alef for consistent matching)
    "\u0671": "\u0627",  # ٱ -> ا
    "\u0624": "\u0648",  # ؤ -> و
    "\u0640": "",        # Tatweel / Kashida ـ
    "\u00a0": " ",       # Non-breaking space -> space
    "\u200b": "",        # Zero-width space -> removed
    "\u200e": "",        # LTR mark
    "\u200f": "",        # RTL mark
    "\ufeff": "",        # BOM
}

TRANSLATION_TABLE = str.maketrans(CHAR_MAP)

# ZWNJ standardization: replace multiple ZWNJs or ZWNJ next to whitespace
MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
SPACE_ZWNJ_RE = re.compile(r"\s*\u200c+\s*")
# Collapse excessive repeated letters (3+ consecutive identical letters -> 2)
REPEATED_CHAR_RE = re.compile(r"(.)\1{2,}")
# Collapse whitespace
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Apply Stage 1 normalization to Persian/English text.

    Steps:
    1. Apply Unicode NFKC normalization for presentation forms.
    2. Unify Arabic characters to standard Persian equivalents.
    3. Strip Arabic/Persian diacritics (Unicode category 'Mn').
    4. Standardize Zero-Width Non-Joiners (ZWNJ / \\u200c).
    5. Collapse elongated repeated characters (3+ -> 2) and extra whitespace.
    6. Lowercase Latin characters.
    """
    if not text:
        return ""

    # Step 1: NFKC helps map Arabic presentation forms to base codepoints
    normalized = unicodedata.normalize("NFKC", text)

    # Step 2: Arabic-to-Persian character unification
    normalized = normalized.translate(TRANSLATION_TABLE)

    # Step 3: Strip diacritics (اعراب، تشدید، تنوین) via Unicode Mn category
    normalized = "".join(
        ch for ch in normalized if unicodedata.category(ch) != "Mn"
    )

    # Step 4: Standardize ZWNJ
    normalized = MULTI_ZWNJ_RE.sub("\u200c", normalized)
    normalized = re.sub(r" \u200c|\u200c ", " ", normalized)
    normalized = normalized.strip("\u200c")

    # Step 5: Lowercase English characters
    normalized = normalized.lower()

    # Step 6: Collapse excessive repeated characters (e.g., سلاااام -> سلاام)
    normalized = REPEATED_CHAR_RE.sub(r"\1\1", normalized)

    # Step 7: Normalize whitespace
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized
