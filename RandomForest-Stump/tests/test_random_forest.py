"""Pytest suite for DecisionStump, RandomForestStumpClassifier, loader, and FastAPI endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app
from src.decision_stump import DecisionStump
from src.loader import load_csv_file, prepare_dataset, stratified_train_test_split
from src.random_forest import RandomForestStumpClassifier


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_stump_numeric_split(criterion: str):
    X = [[1.0, 10.0], [2.0, 12.0], [3.0, 11.0], [10.0, 11.0], [11.0, 12.0], [12.0, 10.0]]
    y = ["A", "A", "A", "B", "B", "B"]

    stump = DecisionStump(criterion=criterion, stump_id=1)
    stump.fit(X, y, feature_names=["x1", "x2"], feature_types=["numeric", "numeric"])

    assert stump.feature_name == "x1"
    assert stump.split_type == "numeric"
    assert stump.threshold is not None
    assert 3.0 <= stump.threshold <= 10.0
    assert stump.impurity_gain > 0.0
    assert stump.predict(X) == y

    meta = stump.to_dict()
    assert meta["stump_id"] == 1
    assert len(meta["branches"]) == 2

    trace = stump.predict_with_trace([15.0, 11.0])
    assert trace["predicted_class"] == "B"
    assert "Predict: B" in trace["trace_text"]


def test_decision_stump_categorical_split_and_fallback():
    X = [["Red", 1.0], ["Red", 2.0], ["Blue", 3.0], ["Green", 4.0], ["Green", 5.0]]
    y = ["Yes", "Yes", "No", "No", "No"]

    stump = DecisionStump(criterion="gini", stump_id=2)
    stump.fit(X, y, feature_names=["color", "score"], feature_types=["categorical", "numeric"])

    assert stump.feature_name == "color"
    assert stump.split_type == "categorical"
    assert stump.predict_one(["Red", 9.0]) == "Yes"
    assert stump.predict_one(["Green", 1.0]) == "No"

    # Unseen category falls back to majority class ("No")
    trace = stump.predict_with_trace(["Yellow", 1.0])
    assert trace["predicted_class"] == "No"
    assert trace["branch_id"] == "unseen_fallback"


def test_random_forest_bagging_oob_importance_and_voting():
    X = [
        [float(i), float(i * 2), float((i % 3) + 1)]
        for i in range(1, 21)
    ]
    y = ["0" if i < 10 else "1" for i in range(20)]
    feature_names = ["f1", "f2", "f3"]
    feature_types = ["numeric", "numeric", "numeric"]

    rf = RandomForestStumpClassifier(
        n_estimators=25,
        max_features="sqrt",
        criterion="gini",
        random_seed=42,
    )
    rf.fit(X, y, feature_names=feature_names, feature_types=feature_types)

    assert len(rf.stumps_) == 25
    assert rf.oob_accuracy_ is not None
    assert 0.0 <= rf.oob_accuracy_ <= 1.0

    # Feature importances sum to ~100%
    total_imp = sum(rf.feature_importances_.values())
    assert pytest.approx(total_imp, abs=0.5) == 100.0

    vote_res = rf.predict_with_votes([18.0, 36.0, 2.0])
    assert vote_res["predicted_class"] == "1"
    assert sum(vote_res["vote_counts"].values()) == 25
    assert len(vote_res["stump_votes"]) == 25


def test_loader_cleans_breast_cancer_and_stratified_split():
    bc = load_csv_file(ROOT_DIR / "datasets" / "breast_cancer.csv")
    assert "id" not in [c.lower() for c in bc["columns"]]
    assert "" not in bc["columns"]
    assert bc["default_target"] == "diagnosis"

    X, y, fnames, ftypes = prepare_dataset(bc)
    assert len(fnames) == 30
    assert all(t == "numeric" for t in ftypes)

    X_tr, X_te, y_tr, y_te, _, _ = stratified_train_test_split(X, y, test_size=0.2, random_seed=42)
    assert len(X_tr) + len(X_te) == len(X)
    assert len(X_te) > 0


def test_fastapi_endpoints():
    client = TestClient(app)

    # Index
    res_root = client.get("/")
    assert res_root.status_code == 200

    # Datasets
    res_ds = client.get("/api/datasets")
    assert res_ds.status_code == 200
    ds_ids = {d["dataset_id"] for d in res_ds.json()["datasets"]}
    assert "breast_cancer" in ds_ids
    assert "heart_disease" in ds_ids

    # Train on heart_disease
    res_train = client.post(
        "/api/train",
        json={
            "dataset_id": "heart_disease",
            "n_estimators": 20,
            "max_features": "sqrt",
            "criterion": "entropy",
            "test_size": 0.2,
            "random_seed": 42,
        },
    )
    assert res_train.status_code == 200
    train_data = res_train.json()
    assert len(train_data["stumps"]) == 20
    assert train_data["metrics"]["test_accuracy"] > 0.7

    # Sample & Predict
    res_sample = client.get("/api/sample/0")
    assert res_sample.status_code == 200
    sample_payload = res_sample.json()["sample"]

    res_pred = client.post("/api/predict", json={"sample": sample_payload})
    assert res_pred.status_code == 200
    pred_data = res_pred.json()
    assert pred_data["total_stumps"] == 20
    assert len(pred_data["stump_votes"]) == 20

    # Custom CSV upload
    csv_content = b"color,size,label\nred,1.2,A\nblue,4.5,B\nred,1.4,A\nblue,4.1,B\ngreen,3.0,B\nred,1.1,A\n"
    res_up = client.post(
        "/api/upload",
        files={"file": ("custom_toy.csv", csv_content, "text/csv")},
    )
    assert res_up.status_code == 200
    assert res_up.json()["dataset"]["dataset_id"] == "custom_toy"
