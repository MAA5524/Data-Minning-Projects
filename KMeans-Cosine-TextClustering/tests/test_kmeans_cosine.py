"""Comprehensive pytest suite for NLP pipeline, TF-IDF, Spherical K-Means, and FastAPI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app
from src.evaluator import (
    compute_elbow_curve,
    cosine_silhouette_score,
    extract_top_keywords,
    project_to_2d_svd,
)
from src.nlp import (
    PERSIAN_STOPWORDS,
    TextPreprocessingPipeline,
    clean_text,
    normalize_text,
    remove_stopwords,
    tokenize_text,
)
from src.sample_data import SAMPLE_DOCUMENTS, SAMPLE_LABELS
from src.spherical_kmeans import SphericalKMeans
from src.vectorizer import TfidfVectorizerScratch


# --- NLP Pipeline Tests ---


def test_normalizer_arabic_to_persian_and_diacritics():
    raw = "كِتابُ يارٍ وَ مدرسةُ أُستاذِ إيرانَ مؤتمر HELLO   سلاااام"
    norm = normalize_text(raw)
    assert "ك" not in norm
    assert "ي" not in norm
    assert "ة" not in norm
    assert "أ" not in norm
    assert "إ" not in norm
    assert "ؤ" not in norm
    assert "ک" in norm
    assert "ی" in norm
    assert "hello" in norm
    # No Arabic diacritics left
    assert "\u064e" not in norm  # fatha
    assert "\u064f" not in norm  # damma
    assert "\u0650" not in norm  # kasra
    assert "  " not in norm


def test_cleaner_removes_noise_and_keeps_hashtag_words():
    raw = "بررسی #هوش_مصنوعی در https://example.com/ai با @user123 قیمت ۱۲۳٬۴۵۶! 🤖 (تست)، ایمیل: a@b.com"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "@user123" not in cleaned
    assert "a@b.com" not in cleaned
    assert "۱۲۳" not in cleaned
    assert "!" not in cleaned
    assert "،" not in cleaned
    assert "هوش" in cleaned
    assert "مصنوعی" in cleaned


def test_tokenizer_zwnj_and_lightweight_stemming():
    text = "شرکت‌های بزرگ کتاب‌ها و مدل‌ترین سیستم‌ها a"
    raw_tokens, stemmed_tokens = tokenize_text(text, use_stemming=True)
    assert "a" not in raw_tokens  # single-char dropped
    assert "شرکت" in stemmed_tokens
    assert "کتاب" in stemmed_tokens
    assert "سیستم" in stemmed_tokens


def test_stopwords_count_and_removal():
    assert len(PERSIAN_STOPWORDS) >= 160
    tokens = ["از", "بورس", "تهران", "در", "the", "market", "است", "بود"]
    filtered = remove_stopwords(tokens)
    assert filtered == ["بورس", "تهران", "market"]


def test_pipeline_trace_structure():
    pipeline = TextPreprocessingPipeline(use_stemming=True, remove_stopwords_flag=True)
    trace = pipeline.process("تيم ملی فوتبال ايران در #جام_جهانی ۲۰۲۶! https://fifa.com")
    d = trace.to_dict()
    for key in (
        "raw",
        "normalized",
        "cleaned",
        "tokens_raw",
        "final_tokens",
        "raw_token_count",
        "final_token_count",
        "removed_token_count",
        "reduction_pct",
    ):
        assert key in d
    assert trace.final_token_count <= trace.raw_token_count
    assert "فوتبال" in trace.final_tokens


# --- TF-IDF Vectorizer Tests ---


def test_tfidf_l2_unit_norm_and_zero_doc_safety():
    docs = [
        ["بورس", "سهام", "تهران", "اقتصاد"],
        ["فوتبال", "تیم", "ملی", "ورزش"],
        [],  # empty document edge case
    ]
    vec = TfidfVectorizerScratch(min_df=1, max_df=1.0, sublinear_tf=True)
    X = vec.fit_transform(docs)
    assert X.shape[0] == 3
    norms = np.linalg.norm(X, axis=1)
    assert np.allclose(norms[0], 1.0, atol=1e-6)
    assert np.allclose(norms[1], 1.0, atol=1e-6)
    assert np.allclose(norms[2], 0.0, atol=1e-6)


# --- Spherical K-Means & Evaluator Tests ---


def test_spherical_kmeans_unit_centroids_and_separation():
    # Two orthogonal-ish synthetic clusters in 6D
    X = np.array(
        [
            [1.0, 0.9, 0.0, 0.0, 0.0, 0.0],
            [0.95, 1.0, 0.05, 0.0, 0.0, 0.0],
            [0.85, 0.95, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.9, 0.0, 0.0],
            [0.0, 0.0, 0.9, 1.0, 0.05, 0.0],
            [0.0, 0.0, 0.85, 0.95, 0.0, 0.0],
        ]
    )
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    model = SphericalKMeans(n_clusters=2, n_init=5, random_seed=7)
    labels = model.fit_predict(X)
    assert model.centroids_ is not None
    centroid_norms = np.linalg.norm(model.centroids_, axis=1)
    assert np.allclose(centroid_norms, 1.0, atol=1e-6)
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]
    sil = cosine_silhouette_score(X, labels)
    assert sil > 0.8


def test_sample_dataset_clustering_quality():
    pipeline = TextPreprocessingPipeline(use_stemming=True, remove_stopwords_flag=True)
    traces, _ = pipeline.process_batch(SAMPLE_DOCUMENTS)
    tokenized = [t.final_tokens for t in traces]

    vec = TfidfVectorizerScratch(min_df=1, max_df=0.95, sublinear_tf=True)
    X = vec.fit_transform(tokenized)

    model = SphericalKMeans(n_clusters=4, n_init=8, random_seed=42)
    labels = model.fit_predict(X)
    assert model.centroids_ is not None

    sil = cosine_silhouette_score(X, labels)
    assert sil > 0.05

    keywords = extract_top_keywords(model.centroids_, vec.feature_names_, top_n=5)
    assert len(keywords) == 4
    assert all(len(kw) > 0 for kw in keywords)

    doc_2d, cent_2d = project_to_2d_svd(X, model.centroids_)
    assert len(doc_2d) == len(SAMPLE_DOCUMENTS)
    assert len(cent_2d) == 4

    elbow = compute_elbow_curve(X, k_min=2, k_max=5, n_init=2, random_seed=42)
    assert len(elbow) == 4
    assert len(SAMPLE_LABELS) == 24


# --- FastAPI Endpoint Tests ---


def test_api_sample_and_cluster_endpoints():
    client = TestClient(app)

    res_sample = client.get("/api/sample")
    assert res_sample.status_code == 200
    sample_data = res_sample.json()
    assert sample_data["count"] == 24
    assert len(sample_data["texts"]) == 24

    res_cluster = client.post(
        "/api/cluster",
        json={
            "texts": sample_data["texts"],
            "n_clusters": 4,
            "use_stemming": True,
            "remove_stopwords": True,
            "sublinear_tf": True,
            "random_seed": 42,
            "run_elbow": True,
        },
    )
    assert res_cluster.status_code == 200
    body = res_cluster.json()
    assert body["metrics"]["n_documents"] == 24
    assert body["metrics"]["n_clusters"] == 4
    assert len(body["clusters"]) == 4
    assert len(body["preprocessing"]["traces"]) == 24
    assert len(body["scatter_2d"]["documents"]) == 24
    assert len(body["scatter_2d"]["centroids"]) == 4
    assert len(body["elbow"]) > 0
