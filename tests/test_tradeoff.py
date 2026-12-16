"""Trade-off predictor (docs/problem-statement.md). The end-to-end test uses real measured rows
(OpenML-CC18, collected by scripts/collect_meta.py) stored in tests/fixtures."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from mpa.engine.advisor.tradeoff import (
    TARGETS,
    TradeoffModel,
    calibrate_margin,
    conformal_quantile,
    evaluate,
    load_runs,
    pareto_mask,
    pick,
)

FIXTURE = Path(__file__).parent / "fixtures" / "meta_runs_cc18_small.jsonl"


def test_pareto_mask_hand_checked() -> None:
    acc = np.array([0.9, 0.8, 0.9, 0.7])
    costs = np.array([[5.0, 1.0], [1.0, 1.0], [6.0, 1.0], [1.0, 2.0]])
    # 0: best acc at cost 5 -> kept; 1: cheapest -> kept; 2: same acc as 0 but dearer -> dominated;
    # 3: worse acc and dearer memory than 1 -> dominated
    assert pareto_mask(acc, costs).tolist() == [True, True, False, False]
    assert pareto_mask(np.array([0.5, 0.5]), np.array([[1.0], [1.0]])).tolist() == [True, True]  # ties kept


def test_conformal_quantile() -> None:
    r = np.arange(1, 10, dtype=float)  # n = 9, alpha 0.1 -> k = ceil(10 * 0.9) = 9
    assert conformal_quantile(r, 0.1) == 9.0
    assert conformal_quantile(r, 0.5) == 5.0  # k = ceil(10 * 0.5) = 5
    assert math.isinf(conformal_quantile(np.array([1.0, 2.0]), 0.1))  # too few residuals: no finite bound


def test_pick_respects_both_budgets() -> None:
    models = np.array(["a", "b", "c"])
    acc, lat, mem = np.array([0.9, 0.8, 0.7]), np.array([10.0, 1.0, 1.0]), np.array([1.0, 5.0, 1.0])
    assert pick(acc, lat, mem, models, 100, 100) == "a"
    assert pick(acc, lat, mem, models, 2, 100) == "b"
    assert pick(acc, lat, mem, models, 2, 2) == "c"
    assert pick(acc, lat, mem, models, 0.5, 0.5) is None


def test_end_to_end_on_real_measurements() -> None:
    df, counts = load_runs(FIXTURE)
    assert counts.get("ok", 0) == len(df) and df["dataset_id"].nunique() >= 6
    model = TradeoffModel().fit(df)
    p = model.predict(df.head(3))
    for t in TARGETS:
        assert (p[f"{t}_lo"] <= p[f"{t}_pred"]).all() and (p[f"{t}_pred"] <= p[f"{t}_hi"]).all()
    rep = evaluate(df, n_folds=3)
    assert rep["n_datasets"] == df["dataset_id"].nunique()
    for t in TARGETS:
        assert 0 <= rep["calibration"][t]["coverage"] <= 1
        assert rep["prediction"][t]["mae"] >= 0
    dec = rep["decision"]
    assert dec["cases"] > 0
    for pol in dec["policies"].values():
        assert pol["mean_regret"] is None or pol["mean_regret"] >= 0  # regret is vs. the feasible oracle
    assert 0 < rep["pareto"]["recall"] <= 1


def test_calibrate_margin_hand_checked() -> None:
    # 10 datasets x 2 models, both predicted at log10 latency -3; "fast" really is -3, the more accurate
    # "acc" really is -2. Latency budgets (10th..90th pct): -3 (x4), -2.5 (x1), -2 (x4).
    # λ = 0: "acc" is picked at -3 and -2.5 -> violations. 0 < λ <= 0.5: abstain at -3, still violate at -2.5
    # (91/451 > 0.1). λ = 0.55: -3 + 0.55 > -2.5, so no violating pick remains.
    n = 10
    df = pd.DataFrame(
        {
            "dataset_id": np.repeat(np.arange(n), 2),
            "lat1_s": np.tile([1e-3, 1e-2], n),
            "mem_bytes": np.full(2 * n, 1e6),
        }
    )
    oof = {
        "lat1_s": np.full(2 * n, -3.0),
        "mem_bytes": np.full(2 * n, 6.0),
        "bal_acc": np.tile([0.5, 0.9], n),
    }
    q = {"lat1_s": 1.0, "mem_bytes": 0.0}  # memory is predicted exactly
    assert calibrate_margin(df, oof, q, risk=0.1) == 0.55
    assert calibrate_margin(df, oof, {"lat1_s": float("inf"), "mem_bytes": 1.0}, risk=0.1) == 1.0


def test_v1_mode_has_no_risk_policy() -> None:
    df, _ = load_runs(FIXTURE)
    rep = evaluate(df, n_folds=3, relative_acc=False, risk=None)
    assert "ours_risk_controlled" not in rep["decision"]["policies"]
    rep2 = evaluate(df, n_folds=3)
    assert "ours_risk_controlled" in rep2["decision"]["policies"]
    assert all(0 <= lam <= 1 for lam in rep2["lambda_per_fold"])
