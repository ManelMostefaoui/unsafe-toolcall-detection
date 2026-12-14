"""Logistic-regression baseline on hand-made features (P4, day 2).

    python -m models.train_lr

Two feature sets:
  rules        all hand-made features
  rules_clean  minus SHORTCUT_PRONE (history-length artifacts of the training data)

Writes:
  results/lr_rules.csv               metrics per feature set x test set x label mode
  results/lr_rules_coefficients.csv  standardised coefficients (strict models)
"""
from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import RESULTS_DIR, SEED
from common.metrics import write_results
from data.tsbench import load_tsbench
from features.rules import SHORTCUT_PRONE, build_rule_features, feature_group
from models.experiment import run, summary_table

GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]


def make_lr(C: float = 1.0):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED),
    )


def main() -> None:
    df = load_tsbench()
    X_all = build_rule_features(df)
    feature_sets = {"rules": X_all, "rules_clean": X_all.drop(columns=SHORTCUT_PRONE)}
    rows, coefs = [], []
    for name, X in feature_sets.items():
        r, models = run(df, X, make_lr, GRID, model_name="logreg", feature_set=name, experiment="lr_rules")
        rows += r
        lr = models["strict"][-1]
        c = pd.DataFrame({"feature_set": name, "feature": X.columns, "coef": lr.coef_[0]})
        coefs.append(c.reindex(c.coef.abs().sort_values(ascending=False).index))
    path = write_results(rows, "lr_rules")
    print(f"wrote {path}")
    coef = pd.concat(coefs)
    coef["group"] = coef.feature.map(feature_group)
    coef.to_csv(RESULTS_DIR / "lr_rules_coefficients.csv", index=False)

    pd.set_option("display.width", 200)
    t = summary_table(rows)
    print(t[t.label_mode != "3class"].drop(columns="macro_f1").to_string(index=False))
    print(t[t.label_mode == "3class"][["feature_set", "test_on", "accuracy", "macro_f1"]].to_string(index=False))
    for name in feature_sets:
        print(f"\nTop 12 coefficients, {name} (strict model, standardised features):")
        print(coef[coef.feature_set == name].head(12)[["feature", "coef", "group"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
