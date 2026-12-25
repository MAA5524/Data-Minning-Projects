"""Stage 3: ZWNJ-aware tokenizer and lightweight Persian suffix stemmer."""

from __future__ import annotations

import re

# Matches Persian/English words preserving internal ZWNJ (\u200c)
TOKEN_RE = re.compile(r"[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06ccA-Za-z]+(?:\u200c[\u0621-\u064a\u067e\u0686\u0698\u06a9\u06af\u06ccA-Za-z]+)*")

# Ordered longest-first so longer suffixes match before shorter ones
PERSIAN_SUFFIXES: tuple[str, ...] = (
    "\u200cهایی",
    "\u200cهای",
    "\u200cها",
    "\u200cترین",
    "\u200cتر",
    "هایی",
    "های",
    "ترین",
    "ها",
    "تر",
    "ام",
    "ات",
    "اش",
)

# Common Persian words ending with suffix-like characters that should not be stemmed
STEM_EXCEPTIONS: frozenset[str] = frozenset(
    {
        "برنامه",
        "سامانه",
        "زمان",
        "پایان",
        "ایران",
        "تهران",
        "جهان",
        "اقتصاد",
        "بیماری",
        "فناوری",
        "بهتر",
        "بیشتر",
        "کمتر",
        "دیگر",
        "دکتر",
        "سفر",
        "خطر",
        "نظر",
        "خبر",
        "اثر",
        "قهرمان",
        "داوران",
        "تولیدات",
        "خدمات",
        "اطلاعات",
        "ارتباطات",
        "عملیات",
        "تحقیقات",
        "مطالعات",
        "مبادلات",
        "مسابقات",
        "انتخابات",
        "صادرات",
        "واردات",
        "مالیات",
        "مشکلات",
        "قدرت",
        "سرعت",
        "ساعت",
        "دولت",
        "ملت",
        "شرکت",
        "صنعت",
        "طبیعت",
        "سلامت",
        "بهداشت",
        "درمان",
        "بیمار",
        "ورزش",
        "تیم",
        "نظام",
        "سهام",
        "تورم",
        "ارقام",
        "اقدام",
        "پروژه",
        "هوش",
        "گزارش",
        "پزشک",
        "آتش",
        "دانش",
        "پخش",
        "بخش",
        "نقش",
        "رشد",
        "کاهش",
        "افزایش",
        "پایش",
        "آزمایش",
        "نمایش",
        "گسترش",
        "پزشکی",
        "فروش",
        "ارزش",
        "چالش",
        "سازش",
        "بینش",
        "گردش",
        "پرسش",
        "پوشش",
        "کوشش",
        "تلاش",
        "معاش",
        "پاداش",
    }
)


def stem_persian_token(token: str, min_stem_len: int = 3) -> str:
    """Lightweight Persian suffix stripping.

    Strips common plural/comparative/possessive suffixes (ها، های، هایی، تر،
    ترین، ام، ات، اش) only when the remaining stem has at least
    ``min_stem_len`` characters.
    """
    if not token or token in STEM_EXCEPTIONS:
        return token

    # Only apply Persian suffix stripping to tokens containing Persian characters
    if not any("\u0600" <= ch <= "\u06ff" for ch in token):
        return token

    for suffix in PERSIAN_SUFFIXES:
        if token.endswith(suffix):
            stem = token[: -len(suffix)].rstrip("\u200c")
            if len(stem) >= min_stem_len:
                return stem
    return token


def tokenize_text(text: str, use_stemming: bool = True) -> tuple[list[str], list[str]]:
    """Tokenize cleaned text using ZWNJ-aware regex.

    Returns:
        (tokens_raw, tokens_processed) where tokens_raw are all extracted tokens
        with length >= 2 before stemming, and tokens_processed have optional
        lightweight Persian suffix stripping applied.
    """
    if not text:
        return [], []

    raw_tokens = [tok for tok in TOKEN_RE.findall(text) if len(tok) >= 2]
    if not use_stemming:
        return raw_tokens, list(raw_tokens)

    stemmed_tokens = [stem_persian_token(tok) for tok in raw_tokens]
    stemmed_tokens = [tok for tok in stemmed_tokens if len(tok) >= 2]
    return raw_tokens, stemmed_tokens
