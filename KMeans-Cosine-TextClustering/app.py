"""FastAPI backend for Spherical K-Means (Cosine) Text Clustering."""

from __future__ import annotations

import csv
import io
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.evaluator import (
    compute_elbow_curve,
    cosine_silhouette_score,
    extract_top_keywords,
    project_to_2d_svd,
)
from src.nlp import TextPreprocessingPipeline
from src.sample_data import SAMPLE_DOCUMENTS, SAMPLE_LABELS
from src.scrapers import scrape_bale_channel, scrape_eitaa_channel
from src.spherical_kmeans import SphericalKMeans
from src.vectorizer import TfidfVectorizerScratch

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Spherical K-Means (Cosine) Text Clustering API",
    description=(
        "Pure Python/NumPy TF-IDF + Spherical K-Means text clustering backend "
        "with a transparent multi-stage Persian & English NLP preprocessing pipeline."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ScrapeRequest(BaseModel):
    platform: Literal["eitaa", "bale"] = "eitaa"
    channel_id: str = Field(..., min_length=1, max_length=128)
    limit: int = Field(default=25, ge=5, le=100)


class ClusterRequest(BaseModel):
    texts: list[str] = Field(..., min_length=2)
    n_clusters: int = Field(default=4, ge=2, le=15)
    use_stemming: bool = True
    remove_stopwords: bool = True
    sublinear_tf: bool = True
    random_seed: int = 42
    run_elbow: bool = True
    min_df: int = Field(default=1, ge=1, le=20)
    max_df: float = Field(default=0.95, gt=0.05, le=1.0)


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page RTL clustering dashboard."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(str(index_file))


@app.get("/api/sample")
async def get_sample_dataset() -> dict:
    """Return the built-in 24-document Persian demo dataset."""
    return {
        "count": len(SAMPLE_DOCUMENTS),
        "texts": SAMPLE_DOCUMENTS,
        "reference_topics": SAMPLE_LABELS,
    }


@app.post("/api/scrape")
async def scrape_channel(payload: ScrapeRequest) -> dict:
    """Scrape public posts from an Eitaa or Bale channel."""
    try:
        if payload.platform == "eitaa":
            texts = await scrape_eitaa_channel(
                payload.channel_id, limit=payload.limit
            )
        else:
            texts = await scrape_bale_channel(
                payload.channel_id, limit=payload.limit
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "platform": payload.platform,
        "channel_id": payload.channel_id,
        "count": len(texts),
        "texts": texts,
    }


@app.post("/api/upload")
async def upload_texts(file: UploadFile = File(...)) -> dict:
    """Extract a list of documents from an uploaded .txt or .csv file."""
    filename = (file.filename or "").lower()
    if not (filename.endswith(".txt") or filename.endswith(".csv")):
        raise HTTPException(
            status_code=400,
            detail="فقط فایل‌های با پسوند .txt یا .csv پشتیبانی می‌شوند.",
        )

    raw_bytes = await file.read()
    try:
        content = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            content = raw_bytes.decode("cp1256")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail="رمزگذاری فایل قابل خواندن نیست. لطفاً فایل را با UTF-8 ذخیره کنید.",
            ) from exc

    texts: list[str] = []
    if filename.endswith(".txt"):
        texts = [line.strip() for line in content.splitlines() if line.strip()]
    else:
        reader = csv.reader(io.StringIO(content))
        rows = list(reader)
        if not rows:
            raise HTTPException(status_code=400, detail="فایل CSV خالی است.")

        # Try detecting a likely text column header
        header = [cell.strip().lower() for cell in rows[0]]
        text_col_idx = 0
        start_row = 0
        candidate_names = {"text", "content", "message", "body", "متن", "خبر", "document"}
        for idx, name in enumerate(header):
            if name in candidate_names:
                text_col_idx = idx
                start_row = 1
                break
        else:
            # If the first row looks like a short header, skip it
            if len(rows) > 1 and len(rows[0][0].split()) <= 2:
                start_row = 1

        for row in rows[start_row:]:
            if not row:
                continue
            cell = row[text_col_idx].strip() if text_col_idx < len(row) else ""
            if not cell:
                cell = " ".join(c.strip() for c in row if c.strip())
            if cell:
                texts.append(cell)

    if not texts:
        raise HTTPException(
            status_code=400, detail="هیچ متن معتبری در فایل آپلودشده یافت نشد."
        )

    return {
        "filename": file.filename,
        "count": len(texts),
        "texts": texts,
    }


@app.post("/api/cluster")
async def cluster_texts(payload: ClusterRequest) -> dict:
    """Run full Persian/English NLP preprocessing, TF-IDF, and Spherical K-Means."""
    start_time = time.perf_counter()

    cleaned_inputs = [t.strip() for t in payload.texts if isinstance(t, str) and t.strip()]
    if len(cleaned_inputs) < 2:
        raise HTTPException(
            status_code=400,
            detail="برای خوشه‌بندی حداقل ۲ متن غیرخالی مورد نیاز است.",
        )

    effective_k = min(payload.n_clusters, len(cleaned_inputs))
    if effective_k < 2:
        raise HTTPException(
            status_code=400,
            detail="تعداد خوشه‌ها باید حداقل ۲ و کمتر یا مساوی تعداد متون باشد.",
        )

    # 1. Multi-stage NLP preprocessing with full traceability
    pipeline = TextPreprocessingPipeline(
        use_stemming=payload.use_stemming,
        remove_stopwords_flag=payload.remove_stopwords,
    )
    traces, preproc_stats = pipeline.process_batch(cleaned_inputs)
    tokenized_docs = [trace.final_tokens for trace in traces]

    # 2. Pure Python/NumPy TF-IDF + L2 Normalization
    vectorizer = TfidfVectorizerScratch(
        min_df=payload.min_df,
        max_df=payload.max_df,
        sublinear_tf=payload.sublinear_tf,
    )
    tfidf_matrix = vectorizer.fit_transform(tokenized_docs)
    vocab_size = len(vectorizer.feature_names_)

    if vocab_size == 0:
        raise HTTPException(
            status_code=400,
            detail="پس از پیش‌پردازش هیچ واژه‌ای در فرهنگ لغت باقی نماند. تنظیمات را بررسی کنید.",
        )

    # 3. Pure NumPy Spherical K-Means
    model = SphericalKMeans(
        n_clusters=effective_k,
        max_iter=100,
        tol=1e-4,
        n_init=5,
        random_seed=payload.random_seed,
    )
    labels = model.fit_predict(tfidf_matrix)
    assert model.centroids_ is not None
    assert model.similarities_ is not None

    # 4. Evaluation, Keywords, 2D SVD Projection & Optional Elbow Curve
    sil_score = cosine_silhouette_score(tfidf_matrix, labels)
    keywords_per_cluster = extract_top_keywords(
        model.centroids_, vectorizer.feature_names_, top_n=6
    )
    doc_coords, centroid_coords = project_to_2d_svd(tfidf_matrix, model.centroids_)

    elbow_data: list[dict] = []
    if payload.run_elbow and len(cleaned_inputs) >= 3:
        elbow_data = compute_elbow_curve(
            tfidf_matrix,
            k_min=2,
            k_max=min(8, len(cleaned_inputs) - 1),
            n_init=3,
            random_seed=payload.random_seed,
        )

    # 5. Assemble structured clusters response
    clusters: list[dict] = []
    for k in range(effective_k):
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == k]
        members = [
            {
                "doc_index": idx,
                "text": cleaned_inputs[idx],
                "similarity": round(float(model.similarities_[idx]), 4),
                "tokens": traces[idx].final_tokens,
                "x": doc_coords[idx]["x"],
                "y": doc_coords[idx]["y"],
            }
            for idx in member_indices
        ]
        members.sort(key=lambda item: item["similarity"], reverse=True)
        avg_cohesion = (
            round(sum(m["similarity"] for m in members) / len(members), 4)
            if members
            else 0.0
        )
        kw_list = keywords_per_cluster[k]
        clusters.append(
            {
                "cluster_id": k,
                "label": "، ".join(str(kw["term"]) for kw in kw_list[:3]) or f"خوشه {k + 1}",
                "size": len(members),
                "avg_cohesion": avg_cohesion,
                "top_keywords": kw_list,
                "centroid_2d": centroid_coords[k],
                "documents": members,
            }
        )

    execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    preproc_stats["vocab_size"] = vocab_size

    return {
        "metrics": {
            "n_documents": len(cleaned_inputs),
            "n_clusters": effective_k,
            "vocab_size": vocab_size,
            "silhouette_score": round(sil_score, 4),
            "avg_intra_similarity": round(model.avg_intra_similarity_, 4),
            "iterations": model.n_iter_,
            "execution_time_ms": execution_time_ms,
        },
        "preprocessing": {
            "stats": preproc_stats,
            "traces": [
                {
                    "doc_index": idx,
                    "cluster_id": int(labels[idx]),
                    **trace.to_dict(),
                }
                for idx, trace in enumerate(traces)
            ],
        },
        "clusters": clusters,
        "scatter_2d": {
            "documents": [
                {
                    "doc_index": idx,
                    "cluster_id": int(labels[idx]),
                    "similarity": round(float(model.similarities_[idx]), 4),
                    "snippet": cleaned_inputs[idx][:110] + ("…" if len(cleaned_inputs[idx]) > 110 else ""),
                    "x": doc_coords[idx]["x"],
                    "y": doc_coords[idx]["y"],
                }
                for idx in range(len(cleaned_inputs))
            ],
            "centroids": [
                {
                    "cluster_id": k,
                    "label": clusters[k]["label"],
                    "x": centroid_coords[k]["x"],
                    "y": centroid_coords[k]["y"],
                }
                for k in range(effective_k)
            ],
        },
        "convergence_history": model.convergence_history_,
        "elbow": elbow_data,
    }
