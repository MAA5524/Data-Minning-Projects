"""Smart CSV dataset loader, cleaner, type-inferrer, and stratified splitter."""

from __future__ import annotations

import csv
import io
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _is_float(value: str) -> bool:
    if value is None:
        return False
    s = value.strip()
    if s == "":
        return False
    try:
        v = float(s)
        return not (math.isnan(v) or math.isinf(v))
    except ValueError:
        return False


def _should_drop_column(header: str, values: List[str]) -> bool:
    h = header.strip()
    hl = h.lower()
    if h == "" or hl == "id" or hl.startswith("unnamed:"):
        return True
    # Drop if all values in the column are empty
    if all((v is None or v.strip() == "") for v in values):
        return True
    return False


def _detect_default_target(columns: List[str]) -> str:
    lower_map = {c.lower(): c for c in columns}
    for candidate in ("diagnosis", "target", "class", "label", "outcome", "y"):
        if candidate in lower_map:
            return lower_map[candidate]
    return columns[-1]


def parse_csv_rows(text: str) -> Dict[str, Any]:
    """Parse raw CSV text, drop ID/empty columns, infer types and stats."""
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if len(rows) < 2:
        raise ValueError("CSV must contain a header row and at least one data row.")

    raw_headers = [h.strip().lstrip("\ufeff") for h in rows[0]]
    data_rows = [r for r in rows[1:] if any(cell.strip() != "" for cell in r)]
    if not data_rows:
        raise ValueError("CSV contains no non-empty data rows.")

    num_cols = len(raw_headers)
    # Pad or trim rows to match header length
    normalized_rows: List[List[str]] = []
    for r in data_rows:
        if len(r) < num_cols:
            r = r + [""] * (num_cols - len(r))
        elif len(r) > num_cols:
            r = r[:num_cols]
        normalized_rows.append([cell.strip() for cell in r])

    # Identify columns to keep
    kept_indices: List[int] = []
    kept_headers: List[str] = []
    for col_idx, header in enumerate(raw_headers):
        col_vals = [row[col_idx] for row in normalized_rows]
        if not _should_drop_column(header, col_vals):
            kept_indices.append(col_idx)
            kept_headers.append(header)

    if len(kept_headers) < 2:
        raise ValueError("Dataset must have at least 1 feature column and 1 target column.")

    cleaned_rows: List[Dict[str, str]] = []
    for row in normalized_rows:
        cleaned_rows.append({kept_headers[i]: row[kept_indices[i]] for i in range(len(kept_headers))})

    # Infer column types & stats
    column_types: Dict[str, str] = {}
    column_stats: Dict[str, Dict[str, Any]] = {}

    for col in kept_headers:
        non_empty = [r[col] for r in cleaned_rows if r[col] != ""]
        if non_empty and all(_is_float(v) for v in non_empty):
            column_types[col] = "numeric"
            nums = [float(v) for v in non_empty]
            column_stats[col] = {
                "type": "numeric",
                "min": round(min(nums), 6),
                "max": round(max(nums), 6),
                "median": round(statistics.median(nums), 6),
                "mean": round(statistics.mean(nums), 6),
            }
        else:
            column_types[col] = "categorical"
            counts = Counter(non_empty)
            unique_vals = sorted(counts.keys())
            column_stats[col] = {
                "type": "categorical",
                "unique_values": unique_vals,
                "mode": counts.most_common(1)[0][0] if counts else "",
            }

    default_target = _detect_default_target(kept_headers)

    return {
        "columns": kept_headers,
        "default_target": default_target,
        "column_types": column_types,
        "column_stats": column_stats,
        "row_count": len(cleaned_rows),
        "rows": cleaned_rows,
    }


def load_csv_file(filepath: str | Path) -> Dict[str, Any]:
    """Load a CSV file from disk."""
    path = Path(filepath)
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    parsed = parse_csv_rows(text)
    parsed["dataset_id"] = path.stem
    parsed["filename"] = path.name
    return parsed


def load_csv_bytes(raw_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Load a CSV from uploaded bytes."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    parsed = parse_csv_rows(text)
    stem = Path(filename).stem
    parsed["dataset_id"] = stem
    parsed["filename"] = filename
    return parsed


def build_dataset_metadata(parsed: Dict[str, Any], target_column: Optional[str] = None) -> Dict[str, Any]:
    """Build API-ready metadata dictionary without raw rows."""
    columns = parsed["columns"]
    target = target_column if target_column in columns else parsed["default_target"]
    feature_columns = [c for c in columns if c != target]
    feature_types = {c: parsed["column_types"][c] for c in feature_columns}
    feature_stats = {c: parsed["column_stats"][c] for c in feature_columns}
    target_values = sorted({str(r[target]) for r in parsed["rows"] if str(r[target]).strip() != ""})

    return {
        "dataset_id": parsed["dataset_id"],
        "filename": parsed.get("filename", f"{parsed['dataset_id']}.csv"),
        "columns": columns,
        "default_target": parsed["default_target"],
        "target_column": target,
        "feature_columns": feature_columns,
        "feature_types": feature_types,
        "feature_stats": feature_stats,
        "target_classes": target_values,
        "row_count": parsed["row_count"],
    }


def scan_datasets(datasets_dir: str | Path) -> Dict[str, Dict[str, Any]]:
    """Scan a directory for *.csv files and load them."""
    base = Path(datasets_dir)
    datasets: Dict[str, Dict[str, Any]] = {}
    if not base.exists():
        return datasets
    for csv_path in sorted(base.glob("*.csv")):
        parsed = load_csv_file(csv_path)
        datasets[parsed["dataset_id"]] = parsed
    return datasets


def prepare_dataset(
    parsed: Dict[str, Any],
    target_column: Optional[str] = None,
) -> Tuple[List[List[Any]], List[str], List[str], List[str]]:
    """Convert parsed CSV rows into (X, y, feature_names, feature_types)."""
    columns = parsed["columns"]
    target = target_column if target_column else parsed["default_target"]
    if target not in columns:
        raise ValueError(f"Target column '{target}' not found in dataset columns: {columns}")

    feature_names = [c for c in columns if c != target]
    feature_types = [parsed["column_types"][c] for c in feature_names]
    stats = parsed["column_stats"]

    X: List[List[Any]] = []
    y: List[str] = []

    for row in parsed["rows"]:
        target_val = str(row[target]).strip()
        if target_val == "":
            continue
        feat_row: List[Any] = []
        for col, ftype in zip(feature_names, feature_types):
            raw_val = row[col]
            if ftype == "numeric":
                if raw_val == "" or not _is_float(raw_val):
                    feat_row.append(float(stats[col]["median"]))
                else:
                    feat_row.append(float(raw_val))
            else:
                if raw_val == "":
                    feat_row.append(str(stats[col].get("mode", "MISSING")))
                else:
                    feat_row.append(str(raw_val))
        X.append(feat_row)
        y.append(target_val)

    if len(X) < 5:
        raise ValueError("Dataset must have at least 5 valid labeled rows.")

    return X, y, feature_names, feature_types


def stratified_train_test_split(
    X: List[List[Any]],
    y: List[str],
    test_size: float = 0.2,
    random_seed: int = 42,
) -> Tuple[List[List[Any]], List[List[Any]], List[str], List[str], List[int], List[int]]:
    """Pure-Python stratified train/test split returning X_train, X_test, y_train, y_test, train_idx, test_idx."""
    if not (0.05 <= test_size <= 0.5):
        raise ValueError("test_size must be between 0.05 and 0.5.")

    rng = random.Random(random_seed)
    by_class: Dict[str, List[int]] = defaultdict(list)
    for idx, label in enumerate(y):
        by_class[label].append(idx)

    train_indices: List[int] = []
    test_indices: List[int] = []

    for label in sorted(by_class.keys()):
        idxs = list(by_class[label])
        rng.shuffle(idxs)
        n_test = max(1, int(round(len(idxs) * test_size))) if len(idxs) > 1 else 0
        if n_test >= len(idxs) and len(idxs) > 1:
            n_test = len(idxs) - 1
        test_indices.extend(idxs[:n_test])
        train_indices.extend(idxs[n_test:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    X_train = [X[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    y_train = [y[i] for i in train_indices]
    y_test = [y[i] for i in test_indices]

    return X_train, X_test, y_train, y_test, train_indices, test_indices
