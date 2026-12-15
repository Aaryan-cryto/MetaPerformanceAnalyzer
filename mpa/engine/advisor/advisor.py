"""The Advisor: recommends models for a dataset from the platform's own experiment history.

Fixes audit bug B2. The original meta-learner (a) was trained on rows from a single dataset and
(b) had no model-identity input, so it predicted one constant for every model. The Advisor:

* learns from (meta-features of dataset, one-hot model identity) -> observed test metric;
* refuses to predict until history covers at least ``min_datasets`` distinct datasets;
* reports leave-one-dataset-out (LODO) error next to a naive baseline (each model's mean score),
  so a user can see whether the meta-learner actually beats "always predict the average".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from mpa.engine.advisor.learners import make_learner
from mpa.engine.advisor.meta_features import SCALE_FREE_FEATURES


@dataclass
class Observation:
    dataset_key: str  # e.g. dataset fingerprint
    meta_features: dict[str, Any]
    model_key: str  # e.g. "sklearn:RandomForestClassifier"
    score: float


@dataclass
class AdvisorReport:
    status: str  # "ok" | "insufficient_data"
    message: str
    metric: str
    n_observations: int
    n_datasets: int
    min_datasets: int
    ranking: list[dict[str, Any]] = field(default_factory=list)
    validation: dict[str, Any] | None = None


class Advisor:
    def __init__(
        self, metric: str, higher_is_better: bool = True, min_datasets: int = 5, learner: str = "rf"
    ) -> None:
        self.metric = metric
        self.higher_is_better = higher_is_better
        self.min_datasets = min_datasets
        self.learner = learner

    def _design(self, obs: list[Observation], models: list[str]) -> pd.DataFrame:
        rows = []
        for o in obs:
            r = {f: float(o.meta_features.get(f, 0.0) or 0.0) for f in SCALE_FREE_FEATURES}
            r.update({f"model={m}": 1.0 if o.model_key == m else 0.0 for m in models})
            rows.append(r)
        return pd.DataFrame(rows)

    def _dedupe(self, obs: list[Observation]) -> list[Observation]:
        """Average repeated runs of the same (dataset, model) so no pair is over-weighted."""
        groups: dict[tuple[str, str], list[Observation]] = {}
        for o in obs:
            groups.setdefault((o.dataset_key, o.model_key), []).append(o)
        return [
            Observation(k[0], g[0].meta_features, k[1], float(np.mean([x.score for x in g])))
            for k, g in groups.items()
        ]

    def validate(self, obs: list[Observation]) -> dict[str, Any]:
        """Leave-one-dataset-out MAE of the meta-learner vs. a per-model-mean baseline."""
        obs = self._dedupe(obs)
        models = sorted({o.model_key for o in obs})
        datasets = sorted({o.dataset_key for o in obs})
        errs, base_errs, rank_hits = [], [], 0
        for held in datasets:
            train = [o for o in obs if o.dataset_key != held]
            test = [o for o in obs if o.dataset_key == held]
            learner = make_learner(self.learner).train(
                self._design(train, models), np.array([o.score for o in train])
            )
            pred = learner.predict(self._design(test, models))
            means = {
                m: np.mean(
                    [o.score for o in train if o.model_key == m] or [np.mean([o.score for o in train])]
                )
                for m in models
            }
            for o, p in zip(test, pred, strict=True):
                errs.append(abs(p - o.score))
                base_errs.append(abs(means[o.model_key] - o.score))
            if len(test) > 1:
                actual_best = max(
                    test, key=lambda o: o.score if self.higher_is_better else -o.score
                ).model_key
                sign = 1 if self.higher_is_better else -1
                pred_best = test[int(np.argmax(sign * np.asarray(pred)))].model_key
                rank_hits += int(pred_best == actual_best)
        n_multi = sum(1 for d in datasets if sum(o.dataset_key == d for o in obs) > 1)
        return {
            "protocol": "leave-one-dataset-out",
            "mae": float(np.mean(errs)),
            "baseline_mae": float(np.mean(base_errs)),
            "baseline": "per-model mean score on the training datasets",
            "beats_baseline": bool(np.mean(errs) < np.mean(base_errs)),
            "top1_hit_rate": rank_hits / n_multi if n_multi else None,
            "n_folds": len(datasets),
        }

    def recommend(
        self, history: list[Observation], meta_features: dict[str, Any], candidates: list[str] | None = None
    ) -> AdvisorReport:
        obs = self._dedupe(history)
        datasets = {o.dataset_key for o in obs}
        models = sorted({o.model_key for o in obs})
        base = AdvisorReport("insufficient_data", "", self.metric, len(obs), len(datasets), self.min_datasets)
        if len(datasets) < self.min_datasets:
            base.message = (
                f"The Advisor needs results on at least {self.min_datasets} distinct datasets for "
                f"'{self.metric}'; history has {len(datasets)}. Run more experiments first."
            )
            return base
        cands = [c for c in (candidates or models) if c in models]
        if not cands:
            base.message = "None of the candidate models appear in the experiment history."
            return base
        learner = make_learner(self.learner).train(
            self._design(obs, models), np.array([o.score for o in obs])
        )
        query = [Observation("query", meta_features, m, 0.0) for m in cands]
        preds = learner.predict(self._design(query, models))
        support = {m: sum(1 for o in obs if o.model_key == m) for m in cands}
        scored = sorted(
            ((m, float(p)) for m, p in zip(cands, preds, strict=True)),
            key=lambda mp: mp[1],
            reverse=self.higher_is_better,
        )
        ranking: list[dict[str, Any]] = [
            {"model": m, "predicted": p, "n_observations": support[m]} for m, p in scored
        ]
        return AdvisorReport(
            "ok",
            "Predictions are estimates from past experiments, not measurements.",
            self.metric,
            len(obs),
            len(datasets),
            self.min_datasets,
            ranking,
            self.validate(obs),
        )
