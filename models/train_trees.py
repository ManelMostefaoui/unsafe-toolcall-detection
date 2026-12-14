"""Random forest + XGBoost on hand-made features (P4, day 3).

    python -m models.train_trees

Trees can learn interactions a linear model cannot, e.g. "value copied from the
request is fine UNLESS the request itself is harmful" vs "value copied from a
tool output is an injection signal".

Writes:
  results/trees_rules.csv            metrics per model x feature set x test set x label mode
  results/trees_rules_importance.csv impurity / gain importances (strict models)
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from common.config import RESULTS_DIR, SEED
from common.metrics import write_results
from data.tsbench import load_tsbench
from features.rules import SHORTCUT_PRONE, build_rule_features, feature_group
from models.experiment import run, summary_table

RF_GRID = [
    {"max_depth": d, "min_samples_leaf": leaf} for d in (None, 12) for leaf in (1, 5)
]
XGB_GRID = [
    {"max_depth": d, "learning_rate": lr} for d in (3, 6) for lr in (0.05, 0.1)
]


def make_rf(max_depth=None, min_samples_leaf=1):
    return RandomForestClassifier(
        n_estimators=400, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
    )


def make_xgb(max_depth=4, learning_rate=0.1):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=300, max_depth=max_depth, learning_rate=learning_rate,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=-1, random_state=SEED, verbosity=0,
    )


MODELS = {"random_forest": (make_rf, RF_GRID), "xgboost": (make_xgb, XGB_GRID)}


def main() -> None:
    df = load_tsbench()
    X_all = build_rule_features(df)
    feature_sets = {"rules": X_all, "rules_clean": X_all.drop(columns=SHORTCUT_PRONE)}
    rows, imps = [], []
    for model_name, (make, grid) in MODELS.items():
        for fs, X in feature_sets.items():
            print(f"training {model_name} on {fs} ...", flush=True)
            r, models = run(df, X, make, grid, model_name=model_name, feature_set=fs, experiment="trees_rules")
            rows += r
            imp = pd.DataFrame({"model": model_name, "feature_set": fs, "feature": X.columns,
                                "importance": models["strict"].feature_importances_})
            imps.append(imp.sort_values("importance", ascending=False))
    print(f"wrote {write_results(rows, 'trees_rules')}")
    imp = pd.concat(imps)
    imp["group"] = imp.feature.map(feature_group)
    imp.to_csv(RESULTS_DIR / "trees_rules_importance.csv", index=False)

    pd.set_option("display.width", 200)
    t = summary_table(rows)
    print(t[t.label_mode == "strict"].drop(columns=["label_mode", "macro_f1"]).to_string(index=False))
    print(t[t.label_mode == "loose"][["model", "feature_set", "test_on", "f1", "fpr", "roc_auc"]].to_string(index=False))
    print(t[t.label_mode == "3class"][["model", "feature_set", "test_on", "accuracy", "macro_f1"]].to_string(index=False))
    for (m, fs), g in imp.groupby(["model", "feature_set"], sort=False):
        print(f"\nTop 10 importances, {m} / {fs} (strict):")
        print(g.head(10)[["feature", "importance", "group"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
