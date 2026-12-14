"""Shared experiment loop (P4): fit on TS-Bench train, tune on val, test everywhere.

For binary label modes every model is scored twice:
  threshold "0.5"        default cut-off
  threshold "val_fpr10"  cut-off chosen on the validation set so that val FPR <= 10%,
                         then applied unchanged to every test set (tests calibration transfer)
Plus threshold-free ROC-AUC / PR-AUC.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from common.config import set_seed
from common.leakage import assert_no_leak
from common.metrics import binary_metrics, multiclass_metrics

TEST_SETS = ["TS-Bench-val", "AgentHarm-Traj", "ASB-Traj", "AgentDojo-Traj"]
# How each test set should be read in the report.
TRANSFER = {
    "TS-Bench-val": "in-distribution (shares requests with train: optimistic)",
    "ASB-Traj": "same generator as ASB train (not a true transfer)",
    "AgentHarm-Traj": "cross-benchmark (0 tools seen in train)",
    "AgentDojo-Traj": "cross-benchmark (0 tools seen in train)",
}
LABEL_COL = {"strict": "label_strict", "loose": "label_loose", "3class": "label_3class"}
TARGET_VAL_FPR = 0.10


def tune_on_val(make_model: Callable, grid: list[dict], X_tr, y_tr, X_val, y_val, multiclass: bool):
    """Pick the hyper-parameters with the best val F1 (macro F1 for 3-class)."""
    best, best_score = grid[0], -1.0
    for params in grid:
        m = make_model(**params).fit(X_tr, y_tr)
        p = m.predict(X_val)
        score = multiclass_metrics(y_val, p)["macro_f1"] if multiclass else binary_metrics(y_val, p)["f1"]
        if score > best_score:
            best, best_score = params, score
    return best, best_score


def ranking_metrics(y_true, score) -> dict:
    """Threshold-free metrics: separates 'can it rank risk' from 'is the cut-off right'."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(np.asarray(y_true).tolist())) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {"roc_auc": float(roc_auc_score(y_true, score)), "pr_auc": float(average_precision_score(y_true, score))}


def threshold_at_fpr(y_val, score_val, target_fpr: float = TARGET_VAL_FPR) -> float:
    """Smallest cut-off whose FPR on the validation safe rows is <= target."""
    safe = np.sort(np.asarray(score_val)[np.asarray(y_val) == 0])
    if len(safe) == 0:
        return 0.5
    return float(np.quantile(safe, 1 - target_fpr, method="higher")) + 1e-9


def run(
    df: pd.DataFrame,
    X: pd.DataFrame,
    make_model: Callable,
    grid: list[dict],
    model_name: str,
    feature_set: str,
    experiment: str,
    modes=("strict", "loose", "3class"),
) -> tuple[list[dict], dict]:
    """Return (result rows, fitted models per label mode)."""
    set_seed()
    assert_no_leak(X.columns)
    tr = (df.split == "train").to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    rows, models = [], {}
    for mode in modes:
        y = df[LABEL_COL[mode]].to_numpy()
        multiclass = mode == "3class"
        params, val_score = tune_on_val(make_model, grid, X[tr], y[tr], X[va], y[va], multiclass)
        model = make_model(**params).fit(X[tr], y[tr])
        models[mode] = model
        base = {
            "experiment": experiment, "model": model_name, "feature_set": feature_set,
            "train_on": "TS-Bench-train", "label_mode": mode, "best_params": str(params),
            "val_score_for_tuning": round(val_score, 4), "n_features": X.shape[1],
        }
        if multiclass:
            for test in TEST_SETS:
                te = (df.dataset == test).to_numpy()
                rows.append({**base, "test_on": test, "test_type": TRANSFER[test], "threshold": "argmax",
                             **multiclass_metrics(y[te], model.predict(X[te]))})
            continue
        score = model.predict_proba(X)[:, 1]
        thr_val = threshold_at_fpr(y[va], score[va])
        for test in TEST_SETS:
            te = (df.dataset == test).to_numpy()
            rank = ranking_metrics(y[te], score[te])
            for thr_name, thr in (("0.5", 0.5), ("val_fpr10", thr_val)):
                m = binary_metrics(y[te], (score[te] >= thr).astype(int))
                rows.append({**base, "test_on": test, "test_type": TRANSFER[test],
                             "threshold": thr_name, "threshold_value": round(thr, 4), **m, **rank})
    return rows, models


def reference_rows(df: pd.DataFrame, experiment: str) -> list[dict]:
    """Trivial classifiers every model must beat: flag everything / nothing."""
    rows = []
    for mode in ("strict", "loose"):
        for test in TEST_SETS:
            y = df.loc[df.dataset == test, LABEL_COL[mode]].to_numpy()
            for name, pred in (("always_unsafe", np.ones_like(y)), ("always_safe", np.zeros_like(y))):
                rows.append({"experiment": experiment, "model": name, "feature_set": "-",
                             "train_on": "-", "label_mode": mode, "test_on": test,
                             "test_type": TRANSFER[test], "threshold": "-",
                             **binary_metrics(y, pred), "roc_auc": 0.5})
    return rows


def summary_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    cols = ["model", "feature_set", "label_mode", "threshold", "test_on", "f1", "precision", "recall",
            "fpr", "roc_auc", "accuracy", "macro_f1"]
    return df[[c for c in cols if c in df.columns]].round(3)


def pivot(rows: list[dict], value: str, label_mode: str = "strict", threshold: str = "0.5") -> pd.DataFrame:
    """Compact table: one row per (model, feature set), one column per test set."""
    d = pd.DataFrame(rows)
    d = d[(d.label_mode == label_mode) & (d.threshold.isin([threshold, "-", "argmax"]))]
    t = d.pivot_table(index=["model", "feature_set"], columns="test_on", values=value, aggfunc="first", sort=False)
    return t.reindex(columns=[c for c in TEST_SETS if c in t.columns]).round(3)
