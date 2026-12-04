"""Pure Python Random Forest Classifier built from Decision Stumps (max_depth=1)."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Union

from src.decision_stump import DecisionStump


class RandomForestStumpClassifier:
    """Bagging + Random Feature Subspace ensemble of depth-1 Decision Stumps."""

    def __init__(
        self,
        n_estimators: int = 50,
        max_features: Union[str, float, int] = "sqrt",
        criterion: str = "gini",
        random_seed: int = 42,
    ):
        if n_estimators < 1:
            raise ValueError("n_estimators must be >= 1.")
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'.")

        self.n_estimators = int(n_estimators)
        self.max_features = max_features
        self.criterion = criterion
        self.random_seed = int(random_seed)

        self.stumps_: List[DecisionStump] = []
        self.classes_: List[str] = []
        self.feature_names_: List[str] = []
        self.feature_types_: List[str] = []
        self.n_features_in_: int = 0
        self.max_features_count_: int = 1
        self.oob_accuracy_: Optional[float] = None
        self.oob_sample_count_: int = 0
        self.feature_importances_: Dict[str, float] = {}

    def _resolve_max_features(self, n_features: int) -> int:
        mf = self.max_features
        if isinstance(mf, str):
            mfl = mf.strip().lower()
            if mfl == "sqrt":
                return max(1, int(math.sqrt(n_features)))
            elif mfl == "log2":
                return max(1, int(math.log2(n_features))) if n_features > 1 else 1
            else:
                try:
                    val = float(mfl)
                    return self._resolve_numeric_max_features(val, n_features)
                except ValueError as exc:
                    raise ValueError(f"Invalid max_features string: {mf}") from exc
        return self._resolve_numeric_max_features(mf, n_features)

    @staticmethod
    def _resolve_numeric_max_features(mf: Union[int, float], n_features: int) -> int:
        if isinstance(mf, float):
            if not (0.0 < mf <= 1.0):
                raise ValueError("Float max_features must be in (0.0, 1.0].")
            return max(1, min(n_features, int(round(mf * n_features))))
        if isinstance(mf, int):
            return max(1, min(n_features, mf))
        raise ValueError(f"Unsupported max_features type: {type(mf)}")

    def fit(
        self,
        X: Sequence[Sequence[Any]],
        y: Sequence[str],
        feature_names: Optional[Sequence[str]] = None,
        feature_types: Optional[Sequence[str]] = None,
    ) -> "RandomForestStumpClassifier":
        """Train n_estimators Decision Stumps using Bootstrap Aggregation and Random Feature Subspace."""
        n_samples = len(X)
        if n_samples == 0:
            raise ValueError("Cannot fit RandomForestStumpClassifier on empty dataset.")

        n_features = len(X[0])
        self.n_features_in_ = n_features
        self.classes_ = sorted(set(y))
        self.feature_names_ = (
            list(feature_names) if feature_names is not None else [f"feature_{i}" for i in range(n_features)]
        )
        self.feature_types_ = (
            list(feature_types)
            if feature_types is not None
            else [
                "numeric" if isinstance(X[0][i], (int, float)) else "categorical"
                for i in range(n_features)
            ]
        )

        m_features = self._resolve_max_features(n_features)
        self.max_features_count_ = m_features

        rng = random.Random(self.random_seed)
        all_feature_indices = list(range(n_features))

        self.stumps_ = []
        oob_votes: Dict[int, Counter] = defaultdict(Counter)
        raw_importances = [0.0] * n_features

        for t in range(self.n_estimators):
            # 1. Bootstrap sample of size N with replacement
            boot_indices = [rng.randrange(n_samples) for _ in range(n_samples)]
            in_bag = set(boot_indices)
            oob_indices = [i for i in range(n_samples) if i not in in_bag]

            X_boot = [X[i] for i in boot_indices]
            y_boot = [y[i] for i in boot_indices]

            # 2. Random feature subspace of size m without replacement
            feat_subspace = sorted(rng.sample(all_feature_indices, m_features))

            # 3. Fit Decision Stump
            stump = DecisionStump(criterion=self.criterion, stump_id=t + 1)
            stump.fit(
                X_boot,
                y_boot,
                feature_names=self.feature_names_,
                feature_types=self.feature_types_,
                feature_indices=feat_subspace,
            )
            self.stumps_.append(stump)

            # 4. Accumulate OOB votes
            for idx in oob_indices:
                pred = stump.predict_one(X[idx])
                oob_votes[idx][pred] += 1

            # 5. Accumulate weighted impurity gain for feature importance
            if stump.feature_index is not None:
                raw_importances[stump.feature_index] += stump.impurity_gain * (stump.root_samples / n_samples)

        # Compute Out-of-Bag (OOB) Accuracy
        oob_correct = 0
        oob_total = 0
        for idx, votes in oob_votes.items():
            if votes:
                oob_total += 1
                pred_label = min(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                if pred_label == y[idx]:
                    oob_correct += 1

        self.oob_sample_count_ = oob_total
        self.oob_accuracy_ = round(oob_correct / oob_total, 6) if oob_total > 0 else None

        # Normalize feature importances to sum to 100.0%
        total_imp = sum(raw_importances)
        if total_imp > 0:
            self.feature_importances_ = {
                self.feature_names_[i]: round(100.0 * raw_importances[i] / total_imp, 4)
                for i in range(n_features)
            }
        else:
            equal_imp = round(100.0 / n_features, 4)
            self.feature_importances_ = {name: equal_imp for name in self.feature_names_}

        return self

    def predict_one(self, sample: Sequence[Any]) -> str:
        """Predict majority-voted class for a single sample."""
        if not self.stumps_:
            raise RuntimeError("RandomForestStumpClassifier must be fitted before predicting.")
        votes = Counter(stump.predict_one(sample) for stump in self.stumps_)
        return min(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def predict(self, X: Sequence[Sequence[Any]]) -> List[str]:
        """Batch prediction via majority voting."""
        return [self.predict_one(row) for row in X]

    def predict_with_votes(self, sample: Sequence[Any]) -> Dict[str, Any]:
        """Predict single sample and return full ensemble vote tally + per-stump traces."""
        if not self.stumps_:
            raise RuntimeError("RandomForestStumpClassifier must be fitted before predicting.")

        vote_counts: Dict[str, int] = {cls: 0 for cls in self.classes_}
        stump_votes: List[Dict[str, Any]] = []

        for stump in self.stumps_:
            trace = stump.predict_with_trace(sample)
            stump_votes.append(trace)
            pred = trace["predicted_class"]
            vote_counts[pred] = vote_counts.get(pred, 0) + 1

        total = len(self.stumps_)
        predicted_class = min(vote_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        vote_percentages = {
            cls: round(100.0 * count / total, 2) for cls, count in vote_counts.items()
        }

        return {
            "predicted_class": predicted_class,
            "confidence_pct": vote_percentages.get(predicted_class, 0.0),
            "total_stumps": total,
            "vote_counts": vote_counts,
            "vote_percentages": vote_percentages,
            "stump_votes": stump_votes,
        }

    def export_stumps(self) -> List[Dict[str, Any]]:
        """Return serialized metadata for all stumps in the forest."""
        return [stump.to_dict() for stump in self.stumps_]
