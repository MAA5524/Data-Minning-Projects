"""Pure Python/NumPy TF-IDF Vectorizer with strict L2 normalization."""

from __future__ import annotations

from collections import Counter

import numpy as np


class TfidfVectorizerScratch:
    """From-scratch TF-IDF vectorizer producing L2-normalized document vectors.

    Formulae:
        - Term Frequency: ``tf`` (or sublinear ``1 + log(tf)`` when enabled)
        - Smooth IDF: ``IDF(t) = log((1 + N) / (1 + df(t))) + 1``
        - L2 Normalization: ``x_hat_i = x_i / ||x_i||_2`` (safe for zero norms)
    """

    def __init__(
        self,
        min_df: int = 1,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
    ) -> None:
        if min_df < 1:
            raise ValueError("min_df must be >= 1.")
        if not (0.0 < max_df <= 1.0):
            raise ValueError("max_df must be in (0.0, 1.0].")
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf

        self.vocabulary_: dict[str, int] = {}
        self.feature_names_: list[str] = []
        self.idf_: np.ndarray = np.array([], dtype=np.float64)
        self.doc_freq_: dict[str, int] = {}

    def fit(self, tokenized_docs: list[list[str]]) -> "TfidfVectorizerScratch":
        """Build vocabulary and compute smooth IDF weights."""
        n_docs = len(tokenized_docs)
        if n_docs == 0:
            raise ValueError("Cannot fit TF-IDF vectorizer on an empty corpus.")

        df_counter: Counter[str] = Counter()
        for tokens in tokenized_docs:
            for term in set(tokens):
                df_counter[term] += 1

        max_doc_count = self.max_df * n_docs if n_docs > 1 else n_docs
        kept_terms = sorted(
            term
            for term, df in df_counter.items()
            if df >= self.min_df and df <= max_doc_count
        )

        # Fallback if strict max_df/min_df filtered everything out on tiny corpora
        if not kept_terms and df_counter:
            kept_terms = sorted(df_counter.keys())

        self.feature_names_ = kept_terms
        self.vocabulary_ = {term: idx for idx, term in enumerate(kept_terms)}
        self.doc_freq_ = {term: df_counter[term] for term in kept_terms}

        idf = np.zeros(len(kept_terms), dtype=np.float64)
        for idx, term in enumerate(kept_terms):
            df = df_counter[term]
            idf[idx] = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        self.idf_ = idf
        return self

    def transform(self, tokenized_docs: list[list[str]]) -> np.ndarray:
        """Transform tokenized documents into an L2-normalized TF-IDF matrix."""
        if not self.vocabulary_:
            return np.zeros((len(tokenized_docs), 0), dtype=np.float64)

        n_docs = len(tokenized_docs)
        n_features = len(self.feature_names_)
        matrix = np.zeros((n_docs, n_features), dtype=np.float64)

        for i, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            tf_counter = Counter(tokens)
            for term, count in tf_counter.items():
                col = self.vocabulary_.get(term)
                if col is None:
                    continue
                tf = (1.0 + np.log(count)) if self.sublinear_tf else float(count)
                matrix[i, col] = tf * self.idf_[col]

        # Strict L2 normalization per document row (zero-norm safe)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        nonzero_mask = (norms.squeeze(axis=1) > 1e-12)
        matrix[nonzero_mask] = matrix[nonzero_mask] / norms[nonzero_mask]
        return matrix

    def fit_transform(self, tokenized_docs: list[list[str]]) -> np.ndarray:
        """Fit vocabulary/IDF and return the L2-normalized TF-IDF matrix."""
        return self.fit(tokenized_docs).transform(tokenized_docs)
