"""Predict quality/latency/memory/training time of candidate models for an unseen dataset, with
split-conformal intervals, and evaluate the budgeted recommendation (docs/problem-statement.md §2, §4).

Usage: python -m mpa.engine.advisor.tradeoff data/meta_runs/<host>.jsonl [--out report.json] [--v1]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from mpa.engine.advisor.learners import make_learner
from mpa.engine.advisor.meta_features import SCALE_FREE_FEATURES

# target -> modelled on log10 scale?
TARGETS: dict[str, bool] = {
    "bal_acc": False,
    "lat1_s": True,
    "lat256_row_s": True,
    "mem_bytes": True,
    "train_s": True,
}
BASELINE_MODEL = "HistGradientBoostingClassifier"


# How every model is measured. Predictions can only be checked against runs made the same way.
MEASURE_SEED = 0
MEASURE_SPLIT = {"test_size": 0.25, "stratify": True}
MEASURE_BENCHMARK = {
    "enabled": True,
    "warmup": 3,
    "repetitions": 30,
    "batch_sizes": [1, 256],
    "max_seconds_per_batch_size": 10,
}


def measured_targets(result: dict[str, Any]) -> dict[str, float | None]:
    """The values in TARGETS, read from a job result."""

    def p50(batch: int) -> float | None:
        batches = (result.get("benchmark") or {}).get("batches", [])
        b = next((x for x in batches if x["batch_size"] == batch), None)
        return b["latency_s"]["p50"] / batch if b else None

    return {
        "bal_acc": result["metrics"]["balanced_accuracy"]["value"],
        "lat1_s": p50(1),
        "lat256_row_s": p50(256),
        "mem_bytes": result["resources"]["peak_rss_delta_bytes"],
        "train_s": result["timing"]["train_wall_s"]["value"],
    }


def runs_filename(hw_key: str) -> str:
    """Measurement file for one device (scripts/collect_meta.py writes it, the API reads it)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", hw_key).strip("_") + ".jsonl"


def load_runs(path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Successful runs as one row per (dataset, model), meta-features expanded; plus status counts."""
    raw = pd.read_json(path, lines=True)
    counts = {str(k): int(v) for k, v in raw["status"].value_counts().items()}
    ok = raw[raw["status"] == "ok"].reset_index(drop=True)
    mf = pd.json_normalize(ok["meta_features"].tolist())[list(SCALE_FREE_FEATURES)]
    df = pd.concat([ok[["dataset_id", "dataset", "model", *TARGETS]], mf], axis=1)
    return df.dropna(subset=list(TARGETS)).reset_index(drop=True), counts


def _scale(t: str, v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.log10(np.maximum(v, 1e-12)) if TARGETS[t] else v


def _y(df: pd.DataFrame, t: str) -> np.ndarray:
    return _scale(t, df[t])


def _unscale(t: str, v: np.ndarray) -> np.ndarray:
    return np.power(10.0, v) if TARGETS[t] else v


def conformal_quantile(abs_residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest |residual| (inf if n is too small)."""
    n = len(abs_residuals)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(abs_residuals)[k - 1]) if k <= n else math.inf


def pareto_mask(acc: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """True where a model is not dominated: no other has >= acc and <= every cost, strictly better in one."""
    keep = np.ones(len(acc), dtype=bool)
    for i in range(len(acc)):
        ge = (acc >= acc[i]) & np.all(costs <= costs[i], axis=1)
        strict = (acc > acc[i]) | np.any(costs < costs[i], axis=1)
        keep[i] = not np.any(ge & strict)
    return keep


LAMBDAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def calibrate_margin(df: pd.DataFrame, oof: dict[str, np.ndarray], q: dict[str, float], risk: float) -> float:
    """Smallest margin λ (in units of the conformal q) whose picks on held-out training datasets
    violate a budget in at most ``risk`` of picks, over 10th..90th-percentile budgets (PROBLEM_STATEMENT §9).
    Falls back to 1.0, the full upper bound."""
    if not (math.isfinite(q["lat1_s"]) and math.isfinite(q["mem_bytes"])):
        return 1.0
    y_lat, y_mem = _y(df, "lat1_s"), _y(df, "mem_bytes")
    lat_b = np.percentile(y_lat, range(10, 100, 10))
    mem_b = np.percentile(y_mem, range(10, 100, 10))
    cases = []  # (dataset positions, L, B) where some model truly fits
    for idx in df.groupby("dataset_id").indices.values():
        for L in lat_b:
            for B in mem_b:
                if ((y_lat[idx] <= L) & (y_mem[idx] <= B)).any():
                    cases.append((idx, L, B))
    for lam in LAMBDAS:
        lat = oof["lat1_s"] + lam * q["lat1_s"]
        mem = oof["mem_bytes"] + lam * q["mem_bytes"]
        picks = viol = 0
        for idx, L, B in cases:
            ok = (lat[idx] <= L) & (mem[idx] <= B)
            if ok.any():
                j = idx[ok][np.argmax(oof["bal_acc"][idx][ok])]
                picks += 1
                viol += bool(y_lat[j] > L or y_mem[j] > B)
        if (viol + 1) / (picks + 1) <= risk:
            return float(lam)
    return 1.0


class _LevelPlusRel:
    """bal_acc = level(dataset) + rel(dataset, model) (PROBLEM_STATEMENT §9, change A)."""

    def __init__(self, level: Any, rel: Any) -> None:
        self.level, self.rel = level, rel

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.level.predict(X[list(SCALE_FREE_FEATURES)])) + np.asarray(self.rel.predict(X))


class TradeoffModel:
    """``relative_acc`` and ``risk`` select protocol v2; ``TradeoffModel(relative_acc=False, risk=None)`` is v1."""

    def __init__(
        self, alpha: float = 0.1, inner_folds: int = 5, relative_acc: bool = True, risk: float | None = 0.1
    ) -> None:
        self.alpha, self.inner_folds = alpha, inner_folds
        self.relative_acc, self.risk = relative_acc, risk
        self.models: list[str] = []
        self.learners: dict[str, Any] = {}
        self.q: dict[str, float] = {}
        self.lam = 1.0
        self.oof: dict[str, np.ndarray] = {}  # inner out-of-fold predictions (log10 for costs)

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[list(SCALE_FREE_FEATURES)].astype(float).fillna(0.0).copy()
        for m in self.models:
            X[f"model={m}"] = (df["model"] == m).astype(float)
        return X

    def _train(self, df: pd.DataFrame, X: pd.DataFrame, t: str) -> Any:
        y = _y(df, t)
        if not (t == "bal_acc" and self.relative_acc):
            return make_learner("rf").train(X, y)
        level = df.groupby("dataset_id")["bal_acc"].transform("mean").to_numpy()
        first = ~df["dataset_id"].duplicated().to_numpy()  # level learner sees one row per dataset
        lv = make_learner("rf").train(X[list(SCALE_FREE_FEATURES)][first], level[first])
        return _LevelPlusRel(lv, make_learner("rf").train(X, y - level))

    def fit(self, df: pd.DataFrame) -> TradeoffModel:
        self.models = sorted(df["model"].unique())
        X, groups = self._X(df), df["dataset_id"].to_numpy()
        folds = min(self.inner_folds, len(set(groups)))
        splits = list(GroupKFold(folds).split(X, groups=groups))
        oof: dict[str, np.ndarray] = {}
        for t in TARGETS:
            y = _y(df, t)
            oof[t] = np.full(len(y), np.nan)  # calibration residuals from datasets unseen by the learner
            for tr, te in splits:
                oof[t][te] = self._train(df.iloc[tr], X.iloc[tr], t).predict(X.iloc[te])
            self.q[t] = conformal_quantile(np.abs(oof[t] - y), self.alpha)
            self.learners[t] = self._train(df, X, t)
        self.oof = oof
        if self.risk is not None:
            self.lam = calibrate_margin(df, oof, self.q, self.risk)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """``df`` needs meta-feature columns and ``model``; returns pred/lo/hi per target in natural units."""
        X = self._X(df)
        out = df[["model"]].copy()
        for t in TARGETS:
            p = self.learners[t].predict(X)
            out[f"{t}_pred"] = _unscale(t, p)
            out[f"{t}_lo"] = _unscale(t, p - self.q[t])
            out[f"{t}_hi"] = _unscale(t, p + self.q[t])
            if self.risk is not None and TARGETS[t]:
                out[f"{t}_rc"] = _unscale(t, p + self.lam * self.q[t])
        return out


def pick(
    acc: np.ndarray,
    lat: np.ndarray,
    mem: np.ndarray,
    models: np.ndarray,
    lat_budget: float,
    mem_budget: float,
) -> str | None:
    """Highest-accuracy model whose (predicted) costs fit both budgets; None = abstain."""
    ok = (lat <= lat_budget) & (mem <= mem_budget)
    return str(models[ok][np.argmax(acc[ok])]) if ok.any() else None


def evaluate(
    df: pd.DataFrame,
    n_folds: int = 10,
    alpha: float = 0.1,
    relative_acc: bool = True,
    risk: float | None = 0.1,
) -> dict[str, Any]:
    groups = df["dataset_id"].to_numpy()
    folds = min(n_folds, len(set(groups)))
    pred = pd.DataFrame(index=df.index)
    lambdas = []
    for tr, te in GroupKFold(folds).split(df, groups=groups):
        train = df.iloc[tr]
        tm = TradeoffModel(alpha, relative_acc=relative_acc, risk=risk).fit(train)
        lambdas.append(tm.lam)
        p = tm.predict(df.iloc[te])
        med = train.groupby("model")[list(TARGETS)].median()  # baseline B1
        for t in TARGETS:
            for k in ("pred", "lo", "hi", "rc"):
                if f"{t}_{k}" in p:
                    pred.loc[df.index[te], f"{t}_{k}"] = p[f"{t}_{k}"].to_numpy()
            pred.loc[df.index[te], f"{t}_b1"] = df.iloc[te]["model"].map(med[t]).to_numpy()
    d = pd.concat([df, pred], axis=1)

    report: dict[str, Any] = {
        "n_rows": len(d),
        "n_datasets": int(d["dataset_id"].nunique()),
        "n_models": int(d["model"].nunique()),
        "folds": folds,
        "alpha": alpha,
        "relative_acc": relative_acc,
        "risk": risk,
        "lambda_per_fold": lambdas if risk is not None else None,
        "prediction": {},
        "calibration": {},
    }
    for t in TARGETS:
        y, ours, b1 = _y(d, t), _scale(t, d[f"{t}_pred"]), _scale(t, d[f"{t}_b1"])
        rho_o, rho_b = [], []
        for _, g in d.groupby("dataset_id"):
            if len(g) >= 3 and g[t].nunique() > 1:
                rho_o.append(spearmanr(g[t], g[f"{t}_pred"]).statistic)
                rho_b.append(spearmanr(g[t], g[f"{t}_b1"]).statistic)
        report["prediction"][t] = {
            "scale": "log10" if TARGETS[t] else "linear",
            "mae": float(np.mean(np.abs(ours - y))),
            "mae_b1": float(np.mean(np.abs(b1 - y))),
            "spearman_within_dataset": float(np.nanmean(rho_o)),
            "spearman_b1": float(np.nanmean(rho_b)),
        }
        inside = (d[t] >= d[f"{t}_lo"]) & (d[t] <= d[f"{t}_hi"])
        width = _scale(t, d[f"{t}_hi"]) - _scale(t, d[f"{t}_lo"])  # same scale as the MAE
        report["calibration"][t] = {
            "coverage": float(inside.mean()),
            "target": 1 - alpha,
            "mean_width": float(np.mean(width)),
        }

    report["decision"] = _decisions(d)
    report["pareto"] = _pareto(d)
    return report


def _decisions(d: pd.DataFrame) -> dict[str, Any]:
    lat_b = np.percentile(d["lat1_s"], [25, 50, 75])
    mem_b = np.percentile(d["mem_bytes"], [25, 50, 75])
    policies = {
        "ours_upper_bound": ("bal_acc_pred", "lat1_s_hi", "mem_bytes_hi"),
        "ours_point": ("bal_acc_pred", "lat1_s_pred", "mem_bytes_pred"),
        "b1_median": ("bal_acc_b1", "lat1_s_b1", "mem_bytes_b1"),
    }
    if "lat1_s_rc" in d:
        policies["ours_risk_controlled"] = ("bal_acc_pred", "lat1_s_rc", "mem_bytes_rc")
    stats: dict[str, dict[str, list[float]]] = {
        p: {"regret": [], "violation": [], "abstain": []} for p in [*policies, "b2_always_hgb"]
    }
    n_cases = 0
    for _, g in d.groupby("dataset_id"):
        models = g["model"].to_numpy()
        for L in lat_b:
            for B in mem_b:
                feasible = (g["lat1_s"] <= L) & (g["mem_bytes"] <= B)
                if not feasible.any():
                    continue  # no model meets the budget on this dataset: nothing to choose
                n_cases += 1
                best = g.loc[feasible, "bal_acc"].max()
                choices = {
                    p: pick(g[a].to_numpy(), g[lt].to_numpy(), g[mm].to_numpy(), models, L, B)
                    for p, (a, lt, mm) in policies.items()
                }
                choices["b2_always_hgb"] = BASELINE_MODEL if BASELINE_MODEL in set(models) else None
                for p, m in choices.items():
                    s = stats[p]
                    s["abstain"].append(m is None)
                    if m is None:
                        continue
                    row = g[g["model"] == m].iloc[0]
                    violated = bool(row["lat1_s"] > L or row["mem_bytes"] > B)
                    s["violation"].append(violated)
                    if not violated:
                        s["regret"].append(best - row["bal_acc"])
    return {
        "budgets": {"lat1_s": lat_b.tolist(), "mem_bytes": mem_b.tolist()},
        "cases": n_cases,
        "policies": {
            p: {
                "mean_regret": float(np.mean(s["regret"])) if s["regret"] else None,
                "violation_rate": float(np.mean(s["violation"])) if s["violation"] else None,
                "abstain_rate": float(np.mean(s["abstain"])),
            }
            for p, s in stats.items()
        },
    }


def _pareto(d: pd.DataFrame) -> dict[str, float]:
    prec, rec = [], []
    for _, g in d.groupby("dataset_id"):
        actual = pareto_mask(g["bal_acc"].to_numpy(), g[["lat1_s", "mem_bytes"]].to_numpy())
        predicted = pareto_mask(g["bal_acc_pred"].to_numpy(), g[["lat1_s_pred", "mem_bytes_pred"]].to_numpy())
        hit = (actual & predicted).sum()
        prec.append(hit / predicted.sum())
        rec.append(hit / actual.sum())
    return {"precision": float(np.mean(prec)), "recall": float(np.mean(rec))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument(
        "--v1", action="store_true", help="protocol v1: absolute accuracy, no risk-controlled rule"
    )
    ap.add_argument("--risk", type=float, default=0.1, help="tolerated violation rate among picks (v2)")
    args = ap.parse_args()
    df, counts = load_runs(args.runs)
    v2 = not args.v1
    report = {
        "status_counts": counts,
        **evaluate(df, args.folds, relative_acc=v2, risk=args.risk if v2 else None),
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
