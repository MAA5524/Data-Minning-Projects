"""TextPreprocessingPipeline orchestrator with full step-by-step tracing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .cleaner import clean_text
from .normalizer import normalize_text
from .stopwords import ALL_STOPWORDS, PERSIAN_STOPWORDS, ENGLISH_STOPWORDS, remove_stopwords
from .tokenizer import tokenize_text


@dataclass
class PreprocessingTrace:
    """Complete stage-by-stage trace for a single document."""

    raw: str
    normalized: str
    cleaned: str
    tokens_raw: list[str]
    final_tokens: list[str]
    raw_token_count: int
    final_token_count: int
    removed_token_count: int
    reduction_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


class TextPreprocessingPipeline:
    """Multi-stage Persian & English NLP preprocessing pipeline.

    Stages:
        1. Normalization (Arabic->Persian unification, diacritic stripping, ZWNJ)
        2. Noise Cleaning (URLs, emails, mentions, emojis, digits, punctuation)
        3. Tokenization & optional lightweight Persian suffix stemming
        4. Stopword removal (160+ Persian + standard English stopwords)
    """

    def __init__(
        self,
        use_stemming: bool = True,
        remove_stopwords_flag: bool = True,
    ) -> None:
        self.use_stemming = use_stemming
        self.remove_stopwords_flag = remove_stopwords_flag

    def process(self, text: str) -> PreprocessingTrace:
        """Process one document and return its complete transformation trace."""
        raw = text if isinstance(text, str) else str(text)
        normalized = normalize_text(raw)
        cleaned = clean_text(normalized)
        tokens_raw, tokens_stemmed = tokenize_text(
            cleaned, use_stemming=self.use_stemming
        )
        final_tokens = (
            remove_stopwords(tokens_stemmed)
            if self.remove_stopwords_flag
            else tokens_stemmed
        )

        raw_count = len(tokens_raw)
        final_count = len(final_tokens)
        removed_count = max(0, raw_count - final_count)
        reduction_pct = (
            round((removed_count / raw_count) * 100.0, 2) if raw_count > 0 else 0.0
        )

        return PreprocessingTrace(
            raw=raw,
            normalized=normalized,
            cleaned=cleaned,
            tokens_raw=tokens_raw,
            final_tokens=final_tokens,
            raw_token_count=raw_count,
            final_token_count=final_count,
            removed_token_count=removed_count,
            reduction_pct=reduction_pct,
        )

    def process_batch(self, texts: list[str]) -> tuple[list[PreprocessingTrace], dict]:
        """Process a batch of documents and compute aggregate reduction stats."""
        traces = [self.process(t) for t in texts]
        total_raw = sum(t.raw_token_count for t in traces)
        total_final = sum(t.final_token_count for t in traces)
        total_removed = max(0, total_raw - total_final)
        overall_reduction = (
            round((total_removed / total_raw) * 100.0, 2) if total_raw > 0 else 0.0
        )
        stats = {
            "total_documents": len(traces),
            "total_raw_tokens": total_raw,
            "total_final_tokens": total_final,
            "total_removed_tokens": total_removed,
            "overall_reduction_pct": overall_reduction,
            "use_stemming": self.use_stemming,
            "remove_stopwords": self.remove_stopwords_flag,
        }
        return traces, stats


__all__ = [
    "TextPreprocessingPipeline",
    "PreprocessingTrace",
    "normalize_text",
    "clean_text",
    "tokenize_text",
    "remove_stopwords",
    "PERSIAN_STOPWORDS",
    "ENGLISH_STOPWORDS",
    "ALL_STOPWORDS",
]
