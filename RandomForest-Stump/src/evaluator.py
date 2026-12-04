"""Pure Python evaluation metrics for classification models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def compute_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """Compute classification accuracy in [0, 1]."""
    if not y_true:
        return 0.0
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return round(correct / len(y_true), 6)


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute confusion matrix (rows = actual, cols = predicted) without scikit-learn."""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    else:
        labels = list(labels)

    idx_map = {label: i for i, label in enumerate(labels)}
    k = len(labels)
    matrix = [[0] * k for _ in range(k)]

    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            matrix[idx_map[yt]][idx_map[yp]] += 1

    return {"labels": labels, "matrix": matrix}


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute per-class and macro-averaged Precision, Recall, and F1-score."""
    cm_data = compute_confusion_matrix(y_true, y_pred, labels=labels)
    lbls = cm_data["labels"]
    mat = cm_data["matrix"]
    k = len(lbls)

    per_class: List[Dict[str, Any]] = []
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for i, label in enumerate(lbls):
        tp = mat[i][i]
        fp = sum(mat[r][i] for r in range(k) if r != i)
        fn = sum(mat[i][c] for c in range(k) if c != i)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        per_class.append(
            {
                "label": label,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1_score": round(f1, 6),
                "support": support,
            }
        )

    macro = {
        "precision": round(sum(precisions) / k, 6) if k > 0 else 0.0,
        "recall": round(sum(recalls) / k, 6) if k > 0 else 0.0,
        "f1_score": round(sum(f1s) / k, 6) if k > 0 else 0.0,
    }

    return {
        "confusion_matrix": cm_data,
        "per_class": per_class,
        "macro_avg": macro,
    }


def evaluate_model(
    model: Any,
    X_train: Sequence[Sequence[Any]],
    y_train: Sequence[str],
    X_test: Sequence[Sequence[Any]],
    y_test: Sequence[str],
    training_time_ms: float,
) -> Dict[str, Any]:
    """Produce full evaluation report for a fitted RandomForestStumpClassifier."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = compute_accuracy(y_train, y_train_pred)
    test_acc = compute_accuracy(y_test, y_test_pred)
    oob_acc = model.oob_accuracy_

    cls_metrics = compute_classification_metrics(
        y_test,
        y_test_pred,
        labels=getattr(model, "classes_", None),
    )

    sorted_importances = [
        {"feature": feat, "importance": imp}
        for feat, imp in sorted(
            model.feature_importances_.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
    ]

    return {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "oob_accuracy": oob_acc,
        "oob_sample_count": getattr(model, "oob_sample_count_", 0),
        "n_estimators": model.n_estimators,
        "max_features_count": getattr(model, "max_features_count_", 1),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "training_time_ms": round(training_time_ms, 2),
        "confusion_matrix": cls_metrics["confusion_matrix"],
        "per_class_metrics": cls_metrics["per_class"],
        "macro_avg": cls_metrics["macro_avg"],
        "feature_importances": sorted_importances,
    }
