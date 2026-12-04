"""Pure Python Decision Stump (depth-1 decision tree) with Gini & Entropy."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple


def compute_impurity(class_counts: Dict[str, int], total: int, criterion: str = "gini") -> float:
    """Compute Gini Index or Shannon Entropy for a class distribution."""
    if total <= 0:
        return 0.0
    if criterion == "gini":
        sum_sq = 0.0
        for count in class_counts.values():
            if count > 0:
                p = count / total
                sum_sq += p * p
        return 1.0 - sum_sq
    elif criterion == "entropy":
        ent = 0.0
        for count in class_counts.values():
            if count > 0:
                p = count / total
                ent -= p * math.log2(p)
        return ent
    else:
        raise ValueError(f"Unsupported criterion: {criterion}. Use 'gini' or 'entropy'.")


def _majority_class(class_counts: Dict[str, int]) -> str:
    """Deterministic majority class (tie-broken alphabetically)."""
    if not class_counts:
        return ""
    return min(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def _purity_pct(class_counts: Dict[str, int], total: int) -> float:
    if total <= 0 or not class_counts:
        return 0.0
    return round(100.0 * max(class_counts.values()) / total, 2)


class DecisionStump:
    """Depth-1 Decision Tree supporting numeric thresholds and multiway categorical splits."""

    def __init__(self, criterion: str = "gini", stump_id: int = 0):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion
        self.stump_id = stump_id

        # Learned attributes
        self.feature_index: Optional[int] = None
        self.feature_name: str = ""
        self.split_type: str = "numeric"
        self.threshold: Optional[float] = None
        self.impurity_before: float = 0.0
        self.impurity_after: float = 0.0
        self.impurity_gain: float = 0.0
        self.root_samples: int = 0
        self.root_class_counts: Dict[str, int] = {}
        self.majority_class: str = ""

        # For numeric: left (<= threshold) & right (> threshold)
        # For categorical: mapping category_value -> branch info
        self.branches: List[Dict[str, Any]] = []
        self._categorical_map: Dict[str, Dict[str, Any]] = {}

    def fit(
        self,
        X: Sequence[Sequence[Any]],
        y: Sequence[str],
        feature_names: Optional[Sequence[str]] = None,
        feature_types: Optional[Sequence[str]] = None,
        feature_indices: Optional[Sequence[int]] = None,
    ) -> "DecisionStump":
        """Fit a single depth-1 stump on (X, y) restricted to feature_indices."""
        n_samples = len(X)
        if n_samples == 0:
            raise ValueError("Cannot fit DecisionStump on empty dataset.")

        n_features = len(X[0])
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        if feature_types is None:
            feature_types = [
                "numeric" if isinstance(X[0][i], (int, float)) else "categorical"
                for i in range(n_features)
            ]
        if feature_indices is None:
            feature_indices = list(range(n_features))

        root_counts = dict(Counter(y))
        self.root_samples = n_samples
        self.root_class_counts = root_counts
        self.majority_class = _majority_class(root_counts)
        self.impurity_before = compute_impurity(root_counts, n_samples, self.criterion)

        best_gain = -1.0
        best_result: Optional[Dict[str, Any]] = None

        for feat_idx in feature_indices:
            ftype = feature_types[feat_idx]
            if ftype == "numeric":
                res = self._best_numeric_split(X, y, feat_idx, root_counts, n_samples)
            else:
                res = self._best_categorical_split(X, y, feat_idx, n_samples)

            if res is not None and res["gain"] > best_gain:
                best_gain = res["gain"]
                best_result = res

        # Fallback if no valid split was found (e.g., all features constant)
        if best_result is None:
            feat_idx = feature_indices[0]
            self.feature_index = feat_idx
            self.feature_name = str(feature_names[feat_idx])
            self.split_type = feature_types[feat_idx]
            self.threshold = 0.0 if self.split_type == "numeric" else None
            self.impurity_after = self.impurity_before
            self.impurity_gain = 0.0
            self.branches = [
                {
                    "branch_id": "all",
                    "condition": "all samples",
                    "samples": n_samples,
                    "class_counts": dict(root_counts),
                    "predicted_class": self.majority_class,
                    "purity_pct": _purity_pct(root_counts, n_samples),
                }
            ]
            self._categorical_map = {}
            return self

        self.feature_index = best_result["feature_index"]
        self.feature_name = str(feature_names[self.feature_index])
        self.split_type = best_result["split_type"]
        self.threshold = best_result.get("threshold")
        self.impurity_after = best_result["impurity_after"]
        self.impurity_gain = max(0.0, best_result["gain"])
        self.branches = best_result["branches"]
        self._categorical_map = best_result.get("categorical_map", {})
        return self

    def _best_numeric_split(
        self,
        X: Sequence[Sequence[Any]],
        y: Sequence[str],
        feat_idx: int,
        root_counts: Dict[str, int],
        n_samples: int,
    ) -> Optional[Dict[str, Any]]:
        pairs = sorted(((float(X[i][feat_idx]), y[i]) for i in range(n_samples)), key=lambda p: p[0])
        unique_vals = sorted({p[0] for p in pairs})
        if len(unique_vals) <= 1:
            return None

        # Candidate midpoints; use up to 100 quantile midpoints if > 100 unique values
        if len(unique_vals) > 100:
            step = (len(unique_vals) - 1) / 100.0
            sampled = [unique_vals[int(round(i * step))] for i in range(101)]
            # Deduplicate while preserving order
            dedup = list(dict.fromkeys(sampled))
            candidate_thresholds = {(dedup[i] + dedup[i + 1]) / 2.0 for i in range(len(dedup) - 1)}
        else:
            candidate_thresholds = {(unique_vals[i] + unique_vals[i + 1]) / 2.0 for i in range(len(unique_vals) - 1)}

        left_counts: Dict[str, int] = defaultdict(int)
        right_counts: Dict[str, int] = defaultdict(int, root_counts)
        left_n = 0
        right_n = n_samples

        best_gain = -1.0
        best_threshold = None
        best_imp_after = self.impurity_before
        best_left_counts: Dict[str, int] = {}
        best_right_counts: Dict[str, int] = {}

        # Single O(N) sweep over sorted pairs
        for i in range(n_samples - 1):
            val, label = pairs[i]
            left_counts[label] += 1
            right_counts[label] -= 1
            if right_counts[label] == 0:
                del right_counts[label]
            left_n += 1
            right_n -= 1

            next_val = pairs[i + 1][0]
            if val == next_val:
                continue

            midpoint = (val + next_val) / 2.0
            if len(unique_vals) > 100:
                # Check if any candidate threshold lies in [val, next_val)
                # Using midpoint directly when it's close or checking candidate_thresholds
                # Actually let's check if midpoint is in candidate_thresholds OR just evaluate
                # quantile midpoints cleanly:
                pass

            # Only evaluate at selected candidate thresholds when > 100 unique values
            if len(unique_vals) > 100 and midpoint not in candidate_thresholds:
                # Check if a quantile threshold falls between val and next_val
                matched = None
                for ct in candidate_thresholds:
                    if val <= ct < next_val:
                        matched = ct
                        break
                if matched is None:
                    continue
                thresh = matched
            else:
                thresh = midpoint

            imp_left = compute_impurity(left_counts, left_n, self.criterion)
            imp_right = compute_impurity(right_counts, right_n, self.criterion)
            imp_after = (left_n / n_samples) * imp_left + (right_n / n_samples) * imp_right
            gain = self.impurity_before - imp_after

            if gain > best_gain:
                best_gain = gain
                best_threshold = thresh
                best_imp_after = imp_after
                best_left_counts = {k: v for k, v in left_counts.items() if v > 0}
                best_right_counts = {k: v for k, v in right_counts.items() if v > 0}

        if best_threshold is None:
            return None

        left_total = sum(best_left_counts.values())
        right_total = sum(best_right_counts.values())

        branches = [
            {
                "branch_id": "left",
                "condition": f"<= {best_threshold:.4f}",
                "samples": left_total,
                "class_counts": best_left_counts,
                "predicted_class": _majority_class(best_left_counts),
                "purity_pct": _purity_pct(best_left_counts, left_total),
            },
            {
                "branch_id": "right",
                "condition": f"> {best_threshold:.4f}",
                "samples": right_total,
                "class_counts": best_right_counts,
                "predicted_class": _majority_class(best_right_counts),
                "purity_pct": _purity_pct(best_right_counts, right_total),
            },
        ]

        return {
            "feature_index": feat_idx,
            "split_type": "numeric",
            "threshold": round(best_threshold, 6),
            "impurity_after": round(best_imp_after, 6),
            "gain": best_gain,
            "branches": branches,
        }

    def _best_categorical_split(
        self,
        X: Sequence[Sequence[Any]],
        y: Sequence[str],
        feat_idx: int,
        n_samples: int,
    ) -> Optional[Dict[str, Any]]:
        groups: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        group_totals: Dict[str, int] = defaultdict(int)

        for i in range(n_samples):
            cat_val = str(X[i][feat_idx])
            groups[cat_val][y[i]] += 1
            group_totals[cat_val] += 1

        if len(groups) <= 1:
            return None

        imp_after = 0.0
        branches: List[Dict[str, Any]] = []
        cat_map: Dict[str, Dict[str, Any]] = {}

        for cat_val in sorted(groups.keys()):
            counts = dict(groups[cat_val])
            total = group_totals[cat_val]
            imp = compute_impurity(counts, total, self.criterion)
            imp_after += (total / n_samples) * imp

            branch = {
                "branch_id": cat_val,
                "condition": f"== {cat_val}",
                "samples": total,
                "class_counts": counts,
                "predicted_class": _majority_class(counts),
                "purity_pct": _purity_pct(counts, total),
            }
            branches.append(branch)
            cat_map[cat_val] = branch

        gain = self.impurity_before - imp_after
        return {
            "feature_index": feat_idx,
            "split_type": "categorical",
            "threshold": None,
            "impurity_after": round(imp_after, 6),
            "gain": gain,
            "branches": branches,
            "categorical_map": cat_map,
        }

    def predict_with_trace(self, sample: Sequence[Any]) -> Dict[str, Any]:
        """Predict class for a single sample and return full decision trace."""
        if self.feature_index is None:
            raise RuntimeError("DecisionStump must be fitted before calling predict_with_trace.")

        val = sample[self.feature_index]

        if len(self.branches) == 1 and self.branches[0]["branch_id"] == "all":
            b = self.branches[0]
            return {
                "stump_id": self.stump_id,
                "feature_name": self.feature_name,
                "feature_value": val,
                "split_type": self.split_type,
                "threshold": self.threshold,
                "branch_id": b["branch_id"],
                "condition": b["condition"],
                "predicted_class": b["predicted_class"],
                "purity_pct": b["purity_pct"],
                "trace_text": (
                    f"{self.feature_name} ({val}) [{b['condition']}] "
                    f"➔ Predict: {b['predicted_class']} (Purity: {b['purity_pct']}%)"
                ),
            }

        if self.split_type == "numeric":
            num_val = float(val)
            b = self.branches[0] if num_val <= self.threshold else self.branches[1]
            formatted_val = f"{num_val:.4g}"
            return {
                "stump_id": self.stump_id,
                "feature_name": self.feature_name,
                "feature_value": num_val,
                "split_type": "numeric",
                "threshold": self.threshold,
                "branch_id": b["branch_id"],
                "condition": b["condition"],
                "predicted_class": b["predicted_class"],
                "purity_pct": b["purity_pct"],
                "trace_text": (
                    f"{self.feature_name} ({formatted_val}) {b['condition']} "
                    f"➔ Predict: {b['predicted_class']} (Purity: {b['purity_pct']}%)"
                ),
            }
        else:
            cat_val = str(val)
            if cat_val in self._categorical_map:
                b = self._categorical_map[cat_val]
                return {
                    "stump_id": self.stump_id,
                    "feature_name": self.feature_name,
                    "feature_value": cat_val,
                    "split_type": "categorical",
                    "threshold": None,
                    "branch_id": b["branch_id"],
                    "condition": b["condition"],
                    "predicted_class": b["predicted_class"],
                    "purity_pct": b["purity_pct"],
                    "trace_text": (
                        f"{self.feature_name} ({cat_val}) {b['condition']} "
                        f"➔ Predict: {b['predicted_class']} (Purity: {b['purity_pct']}%)"
                    ),
                }
            else:
                # Majority-class fallback for unseen category
                fallback_purity = _purity_pct(self.root_class_counts, self.root_samples)
                return {
                    "stump_id": self.stump_id,
                    "feature_name": self.feature_name,
                    "feature_value": cat_val,
                    "split_type": "categorical",
                    "threshold": None,
                    "branch_id": "unseen_fallback",
                    "condition": f"unseen ({cat_val}) -> fallback",
                    "predicted_class": self.majority_class,
                    "purity_pct": fallback_purity,
                    "trace_text": (
                        f"{self.feature_name} ({cat_val}) [unseen fallback] "
                        f"➔ Predict: {self.majority_class} (Purity: {fallback_purity}%)"
                    ),
                }

    def predict_one(self, sample: Sequence[Any]) -> str:
        """Fast single-sample prediction."""
        if self.feature_index is None:
            raise RuntimeError("DecisionStump must be fitted before calling predict_one.")
        val = sample[self.feature_index]
        if len(self.branches) == 1 and self.branches[0]["branch_id"] == "all":
            return self.branches[0]["predicted_class"]
        if self.split_type == "numeric":
            return (
                self.branches[0]["predicted_class"]
                if float(val) <= self.threshold
                else self.branches[1]["predicted_class"]
            )
        cat_val = str(val)
        if cat_val in self._categorical_map:
            return self._categorical_map[cat_val]["predicted_class"]
        return self.majority_class

    def predict(self, X: Sequence[Sequence[Any]]) -> List[str]:
        """Batch prediction."""
        return [self.predict_one(row) for row in X]

    def to_dict(self) -> Dict[str, Any]:
        """Export complete structural metadata for UI visualization."""
        return {
            "stump_id": self.stump_id,
            "feature_index": self.feature_index,
            "feature_name": self.feature_name,
            "split_type": self.split_type,
            "threshold": self.threshold,
            "criterion": self.criterion,
            "impurity_before": round(self.impurity_before, 6),
            "impurity_after": round(self.impurity_after, 6),
            "impurity_gain": round(self.impurity_gain, 6),
            "root_samples": self.root_samples,
            "root_class_counts": self.root_class_counts,
            "majority_class": self.majority_class,
            "branches": self.branches,
        }
