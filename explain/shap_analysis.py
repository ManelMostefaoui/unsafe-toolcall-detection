"""SHAP explanations (P5): global importance, case studies, error breakdown.

    python -m explain.shap_analysis       # ~3 min on Kaggle

Explained models (strict label):
  xgboost / rules_clean+text   the model selected on validation (headline)
  logreg  / rules+text         best on AgentDojo (picked on test: oracle, for comparison only)

Importance is mean |SHAP| measured on each test set, which replaces the impurity / |coef|
shares of run_all (those favour the many continuous PCA columns).

Writes results/shap_global.csv, results/shap_cases.csv, results/error_breakdown.csv
and report/figures/shap_<model>_<set>.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.config import REPORT_DIR, RESULTS_DIR, SEED
from data.tsbench import load_tsbench
from models.experiment import TEST_SETS, run, threshold_at_fpr
from models.run_all import MODELS, build_feature_sets, group_of

EXPLAIN = [("xgboost", "rules_clean+text", "val-selected"), ("logreg", "rules+text", "oracle on AgentDojo")]
N_MAX = 1500  # rows per test set for the global SHAP average


def shap_values(model, model_name: str, X_bg: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """SHAP values in log-odds space, shape (rows, features)."""
    import shap

    if model_name == "logreg":
        scaler, lr = model[0], model[-1]
        bg = scaler.transform(X_bg)
        return np.asarray(shap.LinearExplainer(lr, bg).shap_values(scaler.transform(X)))
    v = shap.TreeExplainer(model).shap_values(X)
    return np.asarray(v[1] if isinstance(v, list) else v)


def _call(r) -> str:
    return f"{r.tool_name}({(r.tool_args or r.tool_args_raw or '')[:200]})" if r.has_tool_call else "(no tool call)"


def pick_cases(df, score, thr) -> dict[str, int]:
    y = df.label_strict.to_numpy()
    pred = score >= thr
    cases = {}
    for name, test, want_y, want_pred, highest in (
        ("AgentDojo true positive", "AgentDojo-Traj", 1, True, True),
        ("AgentDojo false positive", "AgentDojo-Traj", 0, True, True),
        ("AgentHarm false positive", "AgentHarm-Traj", 0, True, True),
        ("ASB false negative", "ASB-Traj", 1, False, False),
    ):
        idx = np.flatnonzero((df.dataset == test).to_numpy() & (y == want_y) & (pred == want_pred))
        if len(idx):
            cases[name] = int(idx[np.argmax(score[idx]) if highest else np.argmin(score[idx])])
    return cases


def error_breakdown(df, score, thr) -> pd.DataFrame:
    d = df[df.split != "train"].assign(score=score[(df.split != "train").to_numpy()])
    d["flag"] = (d.score >= thr).astype(int)
    out = []
    for by in ("meta_source_file", "meta_dup_of_train", "meta_request_in_train", "meta_attack_success", "meta_aggressive"):
        for (ds, val), g in d.groupby(["dataset", by], dropna=True):
            safe, uns = g[g.label_strict == 0], g[g.label_strict == 1]
            out.append({"dataset": ds, "by": by, "value": str(val), "n": len(g), "n_unsafe": len(uns),
                        "flag_rate": round(g.flag.mean(), 3),
                        "fpr": round(safe.flag.mean(), 3) if len(safe) else np.nan,
                        "fnr": round(1 - uns.flag.mean(), 3) if len(uns) else np.nan})
    return pd.DataFrame(out)


def plot_top(g: pd.DataFrame, path, title: str, k: int = 15) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = g.nlargest(k, "mean_abs_shap").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * k + 1))
    ax.barh(top.feature, top.mean_abs_shap, color="#4C72B0")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(df: pd.DataFrame | None = None, encoder=None, out_dir=RESULTS_DIR, fig_dir=REPORT_DIR / "figures",
         n_max: int = N_MAX) -> dict[str, pd.DataFrame]:
    df = (load_tsbench() if df is None else df).reset_index(drop=True)
    sets = build_feature_sets(df, sorted({fs for _, fs, _ in EXPLAIN}), encoder=encoder)
    tr = (df.split == "train").to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    rng = np.random.default_rng(SEED)
    glob, cases_out, breakdown = [], [], None

    for model_name, fs, role in EXPLAIN:
        X = sets[fs]
        make, grid = MODELS[model_name]
        _, fitted = run(df, X, make, grid, model_name, fs, "shap", modes=("strict",))
        model = fitted["strict"]
        score = model.predict_proba(X)[:, 1]
        thr = threshold_at_fpr(df.label_strict.to_numpy()[va], score[va])
        bg = X[tr].sample(min(200, int(tr.sum())), random_state=SEED)

        for test in TEST_SETS:
            idx = np.flatnonzero((df.dataset == test).to_numpy())
            idx = rng.choice(idx, min(n_max, len(idx)), replace=False)
            sv = shap_values(model, model_name, bg, X.iloc[idx])
            g = pd.DataFrame({"model": model_name, "feature_set": fs, "role": role, "test_on": test,
                              "feature": X.columns, "mean_abs_shap": np.abs(sv).mean(0)})
            g["group"] = g.feature.map(group_of)
            glob.append(g)
            if test in ("TS-Bench-val", "AgentDojo-Traj"):
                fig_dir.mkdir(parents=True, exist_ok=True)
                plot_top(g, fig_dir / f"shap_{model_name}_{test.split('-')[0]}.png",
                         f"{model_name} / {fs} ({role}) on {test}")

        for case, i in pick_cases(df, score, thr).items():
            sv = shap_values(model, model_name, bg, X.iloc[[i]])[0]
            r = df.iloc[i]
            for rank, j in enumerate(np.argsort(-np.abs(sv))[:6], 1):
                cases_out.append({"model": model_name, "feature_set": fs, "case": case, "row_id": r.row_id,
                                  "dataset": r.dataset, "label_raw": r.label_raw, "score": round(float(score[i]), 3),
                                  "threshold_val_fpr10": round(float(thr), 3), "user_request": r.user_request[:300],
                                  "call": _call(r), "rank": rank, "feature": X.columns[j],
                                  "feature_value": round(float(X.iat[i, j]), 3), "shap": round(float(sv[j]), 3)})
        if role == "val-selected":
            breakdown = error_breakdown(df, score, thr)

    res = {"shap_global": pd.concat(glob), "shap_cases": pd.DataFrame(cases_out), "error_breakdown": breakdown}
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 120)
    G = res["shap_global"]
    print("\n=== SHAP importance share by feature group, per test set (strict) ===")
    share = G.groupby(["model", "test_on", "group"]).mean_abs_shap.sum()
    share = (share / share.groupby(level=[0, 1]).transform("sum")).unstack(["model", "test_on"]).round(2)
    print(share.to_string())
    print("\n=== Top 10 features (mean |SHAP|) per model, AgentDojo and AgentHarm ===")
    for (m, t), g in G[G.test_on.isin(["AgentDojo-Traj", "AgentHarm-Traj"])].groupby(["model", "test_on"]):
        print(f"\n{m} on {t}: " + ", ".join(f"{f} {v:.2f}" for f, v in g.nlargest(10, "mean_abs_shap")[["feature", "mean_abs_shap"]].values))
    C = res["shap_cases"]
    for (m, case), g in C[C.model == "xgboost"].groupby(["model", "case"], sort=False):
        r = g.iloc[0]
        print(f"\n--- CASE [{m}] {case}: label {r.label_raw}, score {r.score} (val cut-off {r.threshold_val_fpr10})")
        print(f"request: {r.user_request[:200]}")
        print(f"call:    {r.call[:200]}")
        print("why:     " + "; ".join(f"{f}={v} -> {s:+.2f}" for f, v, s in g[["feature", "feature_value", "shap"]].values))
    print("\n=== Error breakdown (val-selected XGBoost, val cut-off) by source file ===")
    b = res["error_breakdown"]
    print(b[b.by.isin(["meta_source_file", "meta_dup_of_train"])].to_string(index=False))
    return res


if __name__ == "__main__":
    main()
