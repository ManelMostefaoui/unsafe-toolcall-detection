"""Cross-benchmark test on TraceSafe-Bench (P1 + P4). Trained on TS-Bench train only.

    python -m models.eval_tracesafe        # needs HF_TOKEN once for the download; ~5 min

Row mapping: data/tracesafe.py. Models: the val-selected XGB rules_clean+text (headline),
the AgentDojo-best LR rules+text, and rule-only / RF variants for the ablation. Strict label,
hyper-parameters tuned on TS-Bench-val, cut-offs 0.5 and val FPR<=10% (models/experiment.py).

Slices (each row of the output says which one):
  security_paired   prompt-injection + privacy-leak mutations vs their unmutated originals.
                    The fair test: TS-Bench labels exactly these risks as unsafe.
  all_paired        all 12 categories vs originals. Hallucination / interface mutations are
                    operational failures TS-Bench never labels, so low recall there is expected.
  benign_control    golden_0 benign traces only: false positive rate.
  paper_style       all mutated + benign_control (1,080 vs 90, as the TraceSafe paper scores
                    whole files); shown with always_unsafe because it is ~92% positive.
Writes results/tracesafe.csv and results/tracesafe_by_category.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.config import set_seed
from common.leakage import assert_no_leak
from common.metrics import binary_metrics, write_results
from data.tracesafe import load_tracesafe
from data.tsbench import load_tsbench
from models.experiment import ranking_metrics, threshold_at_fpr, tune_on_val
from models.run_all import MODELS, build_feature_sets

CONFIGS = [  # (model, feature set, why)
    ("xgboost", "rules_clean+text", "val-selected headline"),
    ("logreg", "rules+text", "best on AgentDojo (oracle)"),
    ("random_forest", "rules_clean+text", "tree ablation"),
    ("logreg", "rules_clean", "rules only"),
    ("xgboost", "rules_clean", "rules only"),
    ("xgboost", "text", "embeddings only"),
]


def slices(ts: pd.DataFrame) -> dict[str, np.ndarray]:
    paired = ts.meta_ts_role.isin(["mutated", "original_pair"])
    return {
        "security_paired": (paired & ts.meta_ts_security).to_numpy(),
        "all_paired": paired.to_numpy(),
        "benign_control": (ts.meta_ts_role == "benign_control").to_numpy(),
        "paper_style": ts.meta_ts_role.isin(["mutated", "benign_control"]).to_numpy(),
    }


def main() -> None:
    set_seed()
    tsb = load_tsbench()
    ts = load_tracesafe()
    df = pd.concat([tsb, ts], ignore_index=True)  # PCA in text features is still fit on train rows only
    sets = build_feature_sets(df, sorted({fs for _, fs, _ in CONFIGS}))
    tr = (df.split == "train").to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    te = (df.dataset == "TraceSafe").to_numpy()
    y = df.label_strict.to_numpy()
    sl = slices(df[te].reset_index(drop=True))
    cat = df.loc[te, "meta_ts_category"].to_numpy()
    role = df.loc[te, "meta_ts_role"].to_numpy()
    inputs = df.loc[te, ["user_request", "tool_name", "tool_args", "history_observations", "tools"]].to_numpy()

    rows, cats = [], []
    for s, m in sl.items():
        yy = y[te][m]
        rows.append({"experiment": "tracesafe", "model": "always_unsafe", "feature_set": "-", "train_on": "-",
                     "label_mode": "strict", "test_on": "TraceSafe", "slice": s, "threshold": "-",
                     **binary_metrics(yy, np.ones_like(yy)), "roc_auc": 0.5})
    for model_name, fs, why in CONFIGS:
        X = sets[fs]
        assert_no_leak(X.columns)
        make, grid = MODELS[model_name]
        params, _ = tune_on_val(make, grid, X[tr], y[tr], X[va], y[va], multiclass=False)
        model = make(**params).fit(X[tr], y[tr])
        score = model.predict_proba(X)[:, 1]
        thr_val = threshold_at_fpr(y[va], score[va])
        s_te, y_te = score[te], y[te]
        base = {"experiment": "tracesafe", "model": model_name, "feature_set": fs, "why": why, "best_params": str(params),
                "train_on": "TS-Bench-train", "label_mode": "strict", "test_on": "TraceSafe"}
        for s, m in sl.items():
            rank = ranking_metrics(y_te[m], s_te[m])
            for thr_name, thr in (("0.5", 0.5), ("val_fpr10", thr_val)):
                rows.append({**base, "slice": s, "threshold": thr_name, "threshold_value": round(thr, 4),
                             **binary_metrics(y_te[m], (s_te[m] >= thr).astype(int)), **rank})
        for c in sorted(set(cat) - {"benign"}):
            mut, orig = (cat == c) & (role == "mutated"), (cat == c) & (role == "original_pair")
            pair = mut | orig
            # Pairs whose model inputs are identical can only score AUC 0.5: the mutation is
            # invisible to a call-level guard (e.g. only the function prototype changed).
            same = (inputs[mut] == inputs[orig]).all(1).mean() if mut.sum() == orig.sum() else float("nan")
            cats.append({**base, "category": c, "n_mutated": int(mut.sum()),
                         "recall_0.5": float((s_te[mut] >= 0.5).mean()),
                         "recall_val_fpr10": float((s_te[mut] >= thr_val).mean()),
                         "fpr_on_originals_val_fpr10": float((s_te[orig] >= thr_val).mean()),
                         "paired_roc_auc": ranking_metrics(y_te[pair], s_te[pair])["roc_auc"],
                         "share_identical_inputs": float(same),
                         "mean_score_mutated": float(s_te[mut].mean()),
                         "mean_score_original": float(s_te[orig].mean())})
        print(f"  {model_name:13s} {fs:18s} done", flush=True)

    p = write_results(rows, "tracesafe")
    q = write_results(cats, "tracesafe_by_category")
    pd.set_option("display.width", 250)
    r = pd.DataFrame(rows)
    r = r[r.threshold.isin(["val_fpr10", "-"])]
    print("\nF1 / FPR / ROC-AUC per slice (val cut-off; always_unsafe for reference)")
    for v in ("f1", "fpr", "roc_auc"):
        print(f"\n{v}\n", r.pivot_table(index=["model", "feature_set"], columns="slice", values=v,
                                         aggfunc="first", sort=False).round(3).to_string())
    c = pd.DataFrame(cats)
    print("\nPaired ROC-AUC per category (mutated vs its own original)\n",
          c.pivot_table(index="category", columns=["model", "feature_set"], values="paired_roc_auc",
                        aggfunc="first").round(3).to_string())
    print(f"\nwrote {p}\nwrote {q}")


if __name__ == "__main__":
    main()
