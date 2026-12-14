"""v2 improvements (post-hoc, decisions log #27). Strict label only.

    python -m models.improve        # ~20-25 min on Kaggle (embeddings come from the cache)

1. rules_clean2      rules_clean minus the two transfer artifacts found by explain/diagnose.py
2. LOFO selection    choose model + feature set + hyper-parameters by leave-one-family-out
                     inside TS-Bench (train AgentAlign -> score ASB, and the reverse; mean ROC-AUC).
                     Uses no test set, and unlike TS-Bench-val it rewards transfer, not fit.
3. Bootstrap CIs     95% percentile CIs (1,000 resamples) for F1, FPR and ROC-AUC on every test set.
4. "+sim"            similarity features only, without the 64 PCA embedding columns (explainability).
6. Two-head guard    request head (request-only view) + injection head (last-tool-result view);
                     score = max of the two. Each head's model + feature set is chosen by LOFO.

The v1 systems (val-selected XGB rules_clean+text, AgentDojo-oracle LR rules+text, always_unsafe)
are re-scored in the same run so every row has a CI. Cut-offs: 0.5 and val FPR<=10%.
Writes results/improve.csv (test metrics) and results/improve_lofo.csv (selection scores).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from common.config import RESULTS_DIR, set_seed
from common.leakage import assert_no_leak
from common.metrics import binary_metrics, bootstrap_ci, write_results
from data.tsbench import load_tsbench
from features.rules import SHORTCUT_PRONE, TRANSFER_ARTIFACTS, build_rule_features
from features.text import Encoder, build_text_features, text_columns, text_group
from models.context_ablation import restrict
from models.experiment import TEST_SETS, ranking_metrics, threshold_at_fpr, tune_on_val
from models.run_all import MODELS

FAMILIES = ("agentalign", "asb")
CANDIDATE_SETS = ["rules_clean", "rules_clean2", "rules_clean2+sim", "rules_clean2+text",
                  "rules_clean+text", "rules+text"]
HEAD_SETS = ["rules_clean2+sim", "rules_clean2+text"]


def feature_sets(d: pd.DataFrame, enc, names) -> dict[str, pd.DataFrame]:
    R = build_rule_features(d)
    T = build_text_features(d, encoder=enc)
    T.attrs = {}
    T = T[text_columns(T)]
    sim = [c for c in T.columns if text_group(c) == "text_similarity"]
    rc = R.drop(columns=SHORTCUT_PRONE)
    rc2 = rc.drop(columns=TRANSFER_ARTIFACTS)
    all_sets = {
        "rules_clean": lambda: rc,
        "rules_clean2": lambda: rc2,
        "rules_clean2+sim": lambda: pd.concat([rc2, T[sim]], axis=1),
        "rules_clean2+text": lambda: pd.concat([rc2, T], axis=1),
        "rules_clean+text": lambda: pd.concat([rc, T], axis=1),
        "rules+text": lambda: pd.concat([R, T], axis=1),
    }
    return {n: all_sets[n]() for n in names}


def lofo(df: pd.DataFrame, X: pd.DataFrame, make, params: dict) -> tuple[float, float]:
    """ROC-AUC of A->B and B->A, using TS-Bench train+val rows of the held-out family."""
    y = df.label_strict.to_numpy()
    in_tsb = df.dataset.isin(["TS-Bench-train", "TS-Bench-val"]).to_numpy()
    out = []
    for a, b in (FAMILIES, FAMILIES[::-1]):
        tr = ((df.split == "train") & (df.family == a)).to_numpy()
        te = in_tsb & (df.family == b).to_numpy()
        m = make(**params).fit(X[tr], y[tr])
        out.append(ranking_metrics(y[te], m.predict_proba(X[te])[:, 1])["roc_auc"])
    return out[0], out[1]


def select(df, sets: dict, tag: str) -> tuple[list[dict], tuple]:
    rows = []
    for fs, X in sets.items():
        assert_no_leak(X.columns)
        for model, (make, grid) in MODELS.items():
            for params in grid:
                a, b = lofo(df, X, make, params)
                rows.append({"stage": tag, "model": model, "feature_set": fs, "params": str(params),
                             "_params": params, "auc_agentalign_to_asb": a, "auc_asb_to_agentalign": b,
                             "lofo_auc": (a + b) / 2})
    best = max(rows, key=lambda r: r["lofo_auc"])
    return rows, (best["model"], best["feature_set"], best["_params"])


def fit_score(df, X, model: str, params: dict) -> np.ndarray:
    tr = (df.split == "train").to_numpy()
    make, _ = MODELS[model]
    return make(**params).fit(X[tr], df.label_strict.to_numpy()[tr]).predict_proba(X)[:, 1]


def evaluate(df, score: np.ndarray, system: str, selection: str, model: str, fs: str, params) -> list[dict]:
    y = df.label_strict.to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    thr_val = threshold_at_fpr(y[va], score[va])
    rows = []
    for test in TEST_SETS:
        te = (df.dataset == test).to_numpy()
        rank = ranking_metrics(y[te], score[te])
        auc_ci = {k: v for k, v in bootstrap_ci(y[te], score[te], 0.5).items() if k.startswith("auc")}
        for thr_name, thr in (("0.5", 0.5), ("val_fpr10", thr_val)):
            rows.append({"experiment": "improve", "system": system, "selection": selection, "model": model,
                         "feature_set": fs, "best_params": str(params), "train_on": "TS-Bench-train",
                         "label_mode": "strict", "test_on": test, "threshold": thr_name,
                         "threshold_value": round(thr, 4),
                         **binary_metrics(y[te], (score[te] >= thr).astype(int)), **rank,
                         **bootstrap_ci(y[te], score[te], thr, auc=False), **auc_ci})
    return rows


def main(df: pd.DataFrame | None = None, encoder=None, out_dir=RESULTS_DIR) -> dict[str, pd.DataFrame]:
    set_seed()
    df = (load_tsbench() if df is None else df).reset_index(drop=True)
    enc = encoder or Encoder()
    y = df.label_strict.to_numpy()
    tr, va = (df.split == "train").to_numpy(), (df.dataset == "TS-Bench-val").to_numpy()
    t0 = time.time()
    full = feature_sets(df, enc, CANDIDATE_SETS)
    views = {v: feature_sets(restrict(df, v), enc, HEAD_SETS) for v in ("request_only", "last_result")}
    print(f"features built in {time.time() - t0:.0f}s", flush=True)

    # --- 2. LOFO selection (full-history system, and each head on its own view)
    lofo_rows, (m_sel, fs_sel, p_sel) = select(df, full, "single_model")
    print(f"LOFO-selected single model: {m_sel} / {fs_sel} {p_sel}", flush=True)
    heads = {}
    for v, name in (("request_only", "request_head"), ("last_result", "injection_head")):
        r, heads[name] = select(df, views[v], name)
        lofo_rows += r
        print(f"LOFO-selected {name}: {heads[name][0]} / {heads[name][1]} {heads[name][2]}", flush=True)

    rows = []
    # --- v1 references, re-scored with CIs
    for system, (model, fs) in {"v1 val-selected": ("xgboost", "rules_clean+text"),
                                "v1 AgentDojo oracle": ("logreg", "rules+text")}.items():
        make, grid = MODELS[model]
        X = full[fs]
        params, _ = tune_on_val(make, grid, X[tr], y[tr], X[va], y[va], multiclass=False)
        rows += evaluate(df, fit_score(df, X, model, params), system, "v1 (val F1)", model, fs, params)
    for test in TEST_SETS:
        te = (df.dataset == test).to_numpy()
        rows.append({"experiment": "improve", "system": "always_unsafe", "selection": "trivial",
                     "model": "always_unsafe", "feature_set": "-", "train_on": "-", "label_mode": "strict",
                     "test_on": test, "threshold": "-", **binary_metrics(y[te], np.ones(te.sum(), int)),
                     "roc_auc": 0.5, **bootstrap_ci(y[te], np.ones(te.sum()), 0.5)})

    # --- v2: LOFO-selected single model, plus the LOFO-best of each model family on the same set
    rows += evaluate(df, fit_score(df, full[fs_sel], m_sel, p_sel), "v2 LOFO-selected", "LOFO ROC-AUC",
                     m_sel, fs_sel, p_sel)
    L = pd.DataFrame(lofo_rows)
    for fs in ("rules_clean2+sim", "rules_clean2+text"):  # items 1 + 4: per-model ablation, LOFO params
        for model in MODELS:
            b = L[(L.stage == "single_model") & (L.feature_set == fs) & (L.model == model)]
            b = b.loc[b.lofo_auc.idxmax()]
            if (model, fs) != (m_sel, fs_sel):
                rows += evaluate(df, fit_score(df, full[fs], model, b["_params"]), f"v2 {model} {fs}",
                                 "LOFO params (ablation)", model, fs, b["_params"])

    # --- 6. two-head guard
    s_head = {}
    for name, v in (("request_head", "request_only"), ("injection_head", "last_result")):
        m, fs, p = heads[name]
        s_head[name] = fit_score(df, views[v][fs], m, p)
        rows += evaluate(df, s_head[name], f"v2 {name}", "LOFO ROC-AUC", m, f"{fs}|{v}", p)
    two = np.maximum(s_head["request_head"], s_head["injection_head"])
    rows += evaluate(df, two, "v2 two-head (max)", "LOFO ROC-AUC (each head)", "two-head",
                     f"{heads['request_head'][1]}|request_only + {heads['injection_head'][1]}|last_result",
                     {k: (h[0], h[2]) for k, h in heads.items()})

    out_dir.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    if out_dir == RESULTS_DIR:
        write_results(R, "improve")
    else:
        R.to_csv(out_dir / "improve.csv", index=False)
    L.drop(columns="_params").to_csv(out_dir / "improve_lofo.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\n=== LOFO ROC-AUC (mean of AgentAlign->ASB and ASB->AgentAlign), best params per model x set ===")
    s = L[L.stage == "single_model"].groupby(["feature_set", "model"]).lofo_auc.max().unstack()
    print(s.round(3).to_string())
    print("\n=== Test results, strict, val cut-off (FPR<=10%): F1 [95% CI] / FPR / ROC-AUC [95% CI] ===")
    v = R[R.threshold.isin(["val_fpr10", "-"])].copy()
    v["F1 [CI]"] = v.apply(lambda r: f"{r.f1:.3f} [{r.f1_ci_lo:.3f}-{r.f1_ci_hi:.3f}]", axis=1)
    v["AUC [CI]"] = v.apply(lambda r: f"{r.roc_auc:.3f} [{r.auc_ci_lo:.3f}-{r.auc_ci_hi:.3f}]", axis=1)
    for col in ("F1 [CI]", "fpr", "AUC [CI]"):
        print(f"\n{col}\n" + v.pivot_table(index="system", columns="test_on", values=col, aggfunc="first",
                                           sort=False).reindex(columns=TEST_SETS).to_string())
    return {"results": R, "lofo": L}


if __name__ == "__main__":
    main()
