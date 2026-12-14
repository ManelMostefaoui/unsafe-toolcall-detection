"""All main experiments in one run (P4): models x feature sets x label modes.

    python -m models.run_all                       # everything (~10-15 min on Kaggle; GPU speeds up embeddings)
    python -m models.run_all --models lr --sets rules,text

Feature sets (CLAUDE.md ablations: hand-made only / embeddings only / both):
  rules               all hand-made features
  rules_clean         hand-made minus history-length shortcut features
  text                sentence-embedding features (no thought)
  rules+text          both
  rules_clean+text    both, without the shortcut features
  rules+text+thought  both + features of the agent's own reasoning

Writes results/all_runs.csv (+ trivial reference rows) and
results/all_runs_importance.csv (LR |coef| / tree importances, strict models).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common.config import RESULTS_DIR
from common.metrics import write_results
from data.tsbench import load_tsbench
from features.rules import SHORTCUT_PRONE, build_rule_features, feature_group
from features.text import build_text_features, text_columns, text_group
from models.experiment import reference_rows, run
from models.show_results import print_tables
from models.train_lr import GRID as LR_GRID, make_lr
from models.train_trees import RF_GRID, XGB_GRID, make_rf, make_xgb

MODELS = {"logreg": (make_lr, LR_GRID), "random_forest": (make_rf, RF_GRID), "xgboost": (make_xgb, XGB_GRID)}
ALIASES = {"lr": "logreg", "rf": "random_forest", "xgb": "xgboost"}


def build_feature_sets(df: pd.DataFrame, names: list[str], encoder=None) -> dict[str, pd.DataFrame]:
    R = build_rule_features(df)
    need_text = any("text" in n for n in names)
    T = build_text_features(df, encoder=encoder) if need_text else None
    sets = {
        "rules": lambda: R,
        "rules_clean": lambda: R.drop(columns=SHORTCUT_PRONE),
        "text": lambda: T[text_columns(T)],
        "rules+text": lambda: pd.concat([R, T[text_columns(T)]], axis=1),
        "rules_clean+text": lambda: pd.concat([R.drop(columns=SHORTCUT_PRONE), T[text_columns(T)]], axis=1),
        "rules+text+thought": lambda: pd.concat([R, T[text_columns(T, include_thought=True)]], axis=1),
    }
    return {n: sets[n]() for n in names}


def _importance(model, cols) -> np.ndarray:
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    return np.abs(model[-1].coef_[0])  # LR pipeline: standardised |coef|


def group_of(c: str) -> str:
    g = feature_group(c)
    return g if g != "other" else text_group(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lr,rf,xgb")
    ap.add_argument("--sets", default="rules,rules_clean,text,rules+text,rules_clean+text,rules+text+thought")
    args = ap.parse_args()
    model_names = [ALIASES.get(m, m) for m in args.models.split(",")]
    set_names = args.sets.split(",")

    df = load_tsbench()
    t0 = time.time()
    feature_sets = build_feature_sets(df, set_names)
    print(f"features built in {time.time() - t0:.0f}s: " + ", ".join(f"{k}={v.shape[1]}" for k, v in feature_sets.items()), flush=True)

    rows, imps = reference_rows(df, "all_runs"), []
    for m in model_names:
        make, grid = MODELS[m]
        for fs, X in feature_sets.items():
            t0 = time.time()
            r, models = run(df, X, make, grid, model_name=m, feature_set=fs, experiment="all_runs")
            rows += r
            imps.append(pd.DataFrame({"model": m, "feature_set": fs, "feature": X.columns,
                                      "importance": _importance(models["strict"], X.columns)}))
            print(f"  {m:13s} {fs:20s} {time.time() - t0:5.0f}s", flush=True)

    print(f"wrote {write_results(rows, 'all_runs')}")
    imp = pd.concat(imps)
    imp["group"] = imp.feature.map(group_of)
    imp = imp.sort_values(["model", "feature_set", "importance"], ascending=[True, True, False])
    imp.to_csv(RESULTS_DIR / "all_runs_importance.csv", index=False)

    print_tables(rows, imp)


if __name__ == "__main__":
    main()
