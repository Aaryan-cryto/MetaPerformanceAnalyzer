"""Heuristic dataset difficulty score. Originally ``src/difficulty/difficulty_score.py``.

This is a **hand-weighted heuristic** (weights 0.5 / 0.3 / 0.2 from the original project) that has
not been validated against observed model performance. It is always reported with
``kind="heuristic"`` so it is never mistaken for a measurement.
"""

from __future__ import annotations

from typing import Any

WEIGHTS = {"dimensionality": 0.5, "imbalance": 0.3, "correlation": 0.2}


class DifficultyScorer:
    def compute_score(self, meta_features: dict[str, Any]) -> tuple[float, str]:
        """Original API: returns (score 0-100, category)."""
        r = self.explain(meta_features)
        return r["score"], r["category"]

    def explain(self, meta_features: dict[str, Any]) -> dict[str, Any]:
        fsm = float(meta_features.get("feature_to_sample_ratio") or 0.0)
        imbalance = float(meta_features.get("class_imbalance_ratio") or 1.0)
        corr = float(meta_features.get("mean_correlation") or 0.0)
        parts = {
            "dimensionality": min(max(fsm, 0.0), 1.0),
            "imbalance": min(max((imbalance - 1) / 9.0, 0.0), 1.0),
            "correlation": min(max(corr, 0.0), 1.0),
        }
        score = 100 * sum(WEIGHTS[k] * v for k, v in parts.items())
        category = "Easy" if score < 30 else "Medium" if score < 60 else "Hard"
        return {
            "score": score,
            "category": category,
            "components": parts,
            "weights": WEIGHTS,
            "kind": "heuristic",
            "note": "Unvalidated heuristic from the original project; not a measured quantity.",
        }
