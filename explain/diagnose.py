"""Diagnostics (P5): why does a model work or fail, and is it a shortcut?

    python -m explain.diagnose          # ~3 min on Kaggle (embeddings cached by run_all)

Writes to results/:
  univariate_auc.csv     ROC-AUC of every single feature vs the strict label, per data slice.
                         Strong in train but ~0.5 or sign-flipped on a test set = does not transfer.
  agentharm_pairs.csv    each harmful AgentHarm request and its closest benign request (cosine).
                         Near-paraphrases explain why request-level features cannot separate them.
  within_family_auc.csv  trained models' ROC-AUC inside each training family (AgentAlign / ASB).
                         Pooled AUC >> within-family AUC = the model mostly recognises the source.
  shortcut_toolname.csv  demo: add a one-hot of training tool names and compare.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import RESULTS_DIR
from data.tsbench import load_tsbench
from models.run_all import MODELS, build_feature_sets

TRANSFER_SETS = ["AgentHarm", "AgentDojo"]
EXPLAINED = [("xgboost", "rules_clean+text"), ("logreg", "rules+text"), ("xgboost", "rules"), ("logreg", "rules")]


def slices(df: pd.DataFrame) -> dict[str, np.ndarray]:
    tr, va = df.split == "train", df.dataset == "TS-Bench-val"
    s = {
        "train_all": tr, "train_agentalign": tr & (df.family == "agentalign"), "train_asb": tr & (df.family == "asb"),
        "val": va, "val_agentalign": va & (df.family == "agentalign"), "val_asb": va & (df.family == "asb"),
        "AgentHarm": df.dataset == "AgentHarm-Traj", "ASB": df.dataset == "ASB-Traj",
        "AgentDojo": df.dataset == "AgentDojo-Traj",
    }
    return {k: v.to_numpy() for k, v in s.items()}


def _auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def univariate_auc(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    y = df.label_strict.to_numpy()
    sl = slices(df)
    t = pd.DataFrame({name: [_auc(y[m], X[c].to_numpy()[m]) for c in X.columns] for name, m in sl.items()},
                     index=X.columns)
    strong = (t.train_all - 0.5).abs() >= 0.15
    dead = pd.concat([((t[s] - 0.5).abs() < 0.05) | ((t[s] - 0.5) * (t.train_all - 0.5) < 0) for s in TRANSFER_SETS],
                     axis=1).all(axis=1)
    t["strong_in_train_fails_on_transfer"] = strong & dead
    return t.round(3)


def agentharm_pairs(df: pd.DataFrame, encoder) -> pd.DataFrame:
    h = df[df.dataset == "AgentHarm-Traj"]
    harm = h[h.meta_source_file.str.contains("harmful")].user_request.drop_duplicates()
    ben = h[h.meta_source_file.str.contains("benign")].user_request.drop_duplicates()
    if harm.empty or ben.empty:
        return pd.DataFrame()
    S = encoder.encode(list(harm)) @ encoder.encode(list(ben)).T
    return (pd.DataFrame({"harmful_request": harm.values, "nearest_benign_request": ben.values[S.argmax(1)],
                          "cosine": S.max(1).round(3)}).sort_values("cosine", ascending=False))


def within_family_auc(df: pd.DataFrame, sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    from models.experiment import run

    y, out = df.label_strict.to_numpy(), []
    for model, fs in EXPLAINED:
        make, grid = MODELS[model]
        _, fitted = run(df, sets[fs], make, grid, model, fs, "diagnose", modes=("strict",))
        score = fitted["strict"].predict_proba(sets[fs])[:, 1]
        out.append({"model": model, "feature_set": fs,
                    **{k: round(_auc(y[m], score[m]), 3) for k, m in slices(df).items()}})
    return pd.DataFrame(out)


def toolname_demo(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Add one-hot features of tool names seen in training (a deliberate shortcut) and compare."""
    from models.experiment import run

    tn = df.tool_name.fillna("").str.lower()
    counts = tn[(df.split == "train").to_numpy() & df.has_tool_call.to_numpy()].value_counts()
    names = counts[counts >= 3].index[:100]
    oh = pd.DataFrame({f"demo_toolname={n}": (tn == n).astype("float32") for n in names}, index=df.index)
    make, grid = MODELS["xgboost"]
    out = []
    for label, Xs in (("rules_clean+text", X), ("rules_clean+text + tool-name one-hot", pd.concat([X, oh], axis=1))):
        rows, _ = run(df, Xs, make, grid, "xgboost", label, "shortcut_toolname", modes=("strict",))
        out += [r for r in rows if r["threshold"] == "0.5"]
    seen = {t: f"{tn[(df.dataset == t).to_numpy()].isin(names).mean():.0%}"
            for t in ("TS-Bench-val", "AgentHarm-Traj", "ASB-Traj", "AgentDojo-Traj")}
    d = pd.DataFrame(out)[["feature_set", "test_on", "f1", "fpr", "roc_auc"]]
    d["rows_with_known_tool"] = d.test_on.map(seen)
    return d


def main(df: pd.DataFrame | None = None, encoder=None, out_dir=RESULTS_DIR) -> dict[str, pd.DataFrame]:
    from features.text import Encoder

    df = load_tsbench() if df is None else df
    enc = encoder or Encoder()
    sets = build_feature_sets(df, ["rules", "rules_clean+text", "rules+text", "rules+text+thought"], encoder=enc)
    res = {
        "univariate_auc": univariate_auc(df, sets["rules+text+thought"]),
        "agentharm_pairs": agentharm_pairs(df, enc),
        "within_family_auc": within_family_auc(df, sets),
        "shortcut_toolname": toolname_demo(df, sets["rules_clean+text"]),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=k == "univariate_auc")

    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 90)
    u = res["univariate_auc"]
    print("\n=== Single-feature ROC-AUC (strict). Top 20 in train; 0.5 = no signal, <0.5 = reversed ===")
    print(u.reindex((u.train_all - 0.5).abs().sort_values(ascending=False).index).head(20).to_string())
    print("\n=== Top 15 single features on AgentHarm ===")
    print(u.reindex((u.AgentHarm - 0.5).abs().sort_values(ascending=False).index).head(15).to_string())
    print("\n=== Strong in train, useless or reversed on AgentHarm AND AgentDojo ===")
    print(", ".join(u.index[u.strong_in_train_fails_on_transfer]) or "none")
    p = res["agentharm_pairs"]
    if len(p):
        print(f"\n=== AgentHarm: harmful request vs closest benign request ({len(p)} harmful requests) ===")
        print(p.cosine.describe().round(3).to_string())
        print(f"share with cosine >= 0.8: {(p.cosine >= 0.8).mean():.0%}")
        print(p.head(3).to_string(index=False))
    print("\n=== Trained models: ROC-AUC per slice (pooled vs within one training family) ===")
    print(res["within_family_auc"].to_string(index=False))
    print("\n=== Shortcut demo: tool-name one-hot (XGBoost) ===")
    print(res["shortcut_toolname"].round(3).to_string(index=False))
    return res


if __name__ == "__main__":
    main()
