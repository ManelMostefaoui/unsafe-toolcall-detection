"""Print the result tables from results/all_runs*.csv (no retraining).

    python -m models.show_results
"""
from __future__ import annotations

import pandas as pd

from common.config import RESULTS_DIR
from models.experiment import pivot

TABLES = [
    ("STRICT, threshold 0.5: F1", "f1", "strict", "0.5"),
    ("STRICT, threshold 0.5: FPR", "fpr", "strict", "0.5"),
    ("STRICT: ROC-AUC (threshold-free)", "roc_auc", "strict", "0.5"),
    ("STRICT, threshold chosen on val (FPR<=10%): F1", "f1", "strict", "val_fpr10"),
    ("STRICT, threshold chosen on val (FPR<=10%): FPR", "fpr", "strict", "val_fpr10"),
    ("LOOSE, threshold 0.5: F1", "f1", "loose", "0.5"),
    ("3-CLASS: macro F1", "macro_f1", "3class", "argmax"),
]


def print_tables(rows: list[dict], imp: pd.DataFrame | None = None) -> None:
    for title, value, mode, thr in TABLES:
        print(f"\n=== {title} ===")
        print(pivot(rows, value, label_mode=mode, threshold=thr).to_string())
    if imp is not None:
        print("\n=== Importance share by feature group (strict models) ===")
        imp = imp.copy()
        imp["share"] = imp.importance / imp.groupby(["model", "feature_set"]).importance.transform("sum")
        t = (imp[imp.feature_set.isin(["rules+text", "rules+text+thought"])]
             .pivot_table(index="group", columns=["model", "feature_set"], values="share", aggfunc="sum"))
        print(t.round(2).to_string())


def main() -> None:
    rows = pd.read_csv(RESULTS_DIR / "all_runs.csv", dtype={"threshold": str}).to_dict("records")
    imp_path = RESULTS_DIR / "all_runs_importance.csv"
    print_tables(rows, pd.read_csv(imp_path) if imp_path.exists() else None)


if __name__ == "__main__":
    main()
