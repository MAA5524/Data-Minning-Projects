"""FastAPI backend for Random Forest of Decision Stumps."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.evaluator import evaluate_model
from src.loader import (
    build_dataset_metadata,
    load_csv_bytes,
    prepare_dataset,
    scan_datasets,
    stratified_train_test_split,
)
from src.random_forest import RandomForestStumpClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Random Forest of Decision Stumps API",
    description="Pure Python Random Forest Classifier built from Depth-1 Decision Stumps",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# In-memory application state
APP_STATE: Dict[str, Any] = {
    "datasets": scan_datasets(DATASETS_DIR),
    "active_model": None,
    "active_dataset_id": None,
    "active_target": None,
    "active_feature_names": [],
    "active_feature_types": [],
    "active_X_test": [],
    "active_y_test": [],
}


class TrainRequest(BaseModel):
    dataset_id: str
    target_column: Optional[str] = None
    n_estimators: int = Field(default=50, ge=5, le=300)
    max_features: Union[str, float, int] = "sqrt"
    criterion: str = Field(default="gini")
    test_size: float = Field(default=0.2, ge=0.05, le=0.5)
    random_seed: int = Field(default=42)


class PredictRequest(BaseModel):
    sample: Dict[str, Any]


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the main single-page dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/datasets")
async def list_datasets(
    dataset_id: Optional[str] = Query(default=None),
    target_column: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Return metadata for all available CSV datasets (or a specific dataset with custom target)."""
    datasets = APP_STATE["datasets"]
    if dataset_id is not None:
        if dataset_id not in datasets:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
        return {"dataset": build_dataset_metadata(datasets[dataset_id], target_column=target_column)}

    items = [build_dataset_metadata(parsed) for parsed in datasets.values()]
    return {"datasets": items}


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a custom CSV file and expose its schema for training."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    raw_bytes = await file.read()
    try:
        parsed = load_csv_bytes(raw_bytes, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    dataset_id = parsed["dataset_id"]
    APP_STATE["datasets"][dataset_id] = parsed
    return {"dataset": build_dataset_metadata(parsed)}


@app.post("/api/train")
async def train_forest(req: TrainRequest) -> Dict[str, Any]:
    """Train RandomForestStumpClassifier and return metrics + all serialized stumps."""
    datasets = APP_STATE["datasets"]
    if req.dataset_id not in datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset_id}' not found.")

    parsed = datasets[req.dataset_id]
    target_col = req.target_column or parsed["default_target"]

    try:
        X, y, feature_names, feature_types = prepare_dataset(parsed, target_column=target_col)
        X_train, X_test, y_train, y_test, _, _ = stratified_train_test_split(
            X, y, test_size=req.test_size, random_seed=req.random_seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model = RandomForestStumpClassifier(
        n_estimators=req.n_estimators,
        max_features=req.max_features,
        criterion=req.criterion,
        random_seed=req.random_seed,
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train, feature_names=feature_names, feature_types=feature_types)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, training_time_ms=elapsed_ms)
    stumps = model.export_stumps()

    # Cache active model & test set
    APP_STATE["active_model"] = model
    APP_STATE["active_dataset_id"] = req.dataset_id
    APP_STATE["active_target"] = target_col
    APP_STATE["active_feature_names"] = feature_names
    APP_STATE["active_feature_types"] = feature_types
    APP_STATE["active_X_test"] = X_test
    APP_STATE["active_y_test"] = y_test

    meta = build_dataset_metadata(parsed, target_column=target_col)

    return {
        "dataset_id": req.dataset_id,
        "target_column": target_col,
        "classes": model.classes_,
        "feature_names": feature_names,
        "feature_types": feature_types,
        "feature_stats": meta["feature_stats"],
        "metrics": metrics,
        "stumps": stumps,
    }


@app.get("/api/sample/{index}")
async def get_test_sample(index: int) -> Dict[str, Any]:
    """Return a test sample by index (wraps around) with its ground-truth label."""
    X_test: List[List[Any]] = APP_STATE.get("active_X_test") or []
    y_test: List[str] = APP_STATE.get("active_y_test") or []
    feature_names: List[str] = APP_STATE.get("active_feature_names") or []

    if not X_test:
        raise HTTPException(status_code=400, detail="No trained model/test set available. Train a model first.")

    if index < 0:
        idx = random.randrange(len(X_test))
    else:
        idx = index % len(X_test)

    row = X_test[idx]
    sample_dict = {feat: val for feat, val in zip(feature_names, row)}
    return {
        "index": idx,
        "total_test_samples": len(X_test),
        "sample": sample_dict,
        "ground_truth": y_test[idx],
    }


@app.post("/api/predict")
async def predict_sample(req: PredictRequest) -> Dict[str, Any]:
    """Predict a single sample and return ensemble vote tally + per-stump decision traces."""
    model: Optional[RandomForestStumpClassifier] = APP_STATE.get("active_model")
    if model is None:
        raise HTTPException(status_code=400, detail="No active trained model. Please train a model first.")

    feature_names: List[str] = APP_STATE["active_feature_names"]
    feature_types: List[str] = APP_STATE["active_feature_types"]

    vec: List[Any] = []
    for fname, ftype in zip(feature_names, feature_types):
        if fname not in req.sample:
            raise HTTPException(status_code=400, detail=f"Missing feature '{fname}' in sample payload.")
        raw_val = req.sample[fname]
        if ftype == "numeric":
            try:
                vec.append(float(raw_val))
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Feature '{fname}' expects a numeric value, got '{raw_val}'.",
                ) from exc
        else:
            vec.append(str(raw_val))

    return model.predict_with_votes(vec)
