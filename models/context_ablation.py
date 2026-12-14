"""Context ablation: how much of the trace does the guard need to see?

    python -m models.context_ablation          # ~6 min on Kaggle

The same feature code is run on three views of every row (only the context changes):
  request_only   user request + tools + proposed call; history removed
  last_result    + only the last tool result (and last previous call)
  full_history   + every tool result and previous call (what all other runs use)
Feature set: rules_clean + text (the val-selected set, no history-length shortcuts, no thought).

Answers:
  1. Metrics per view (val cut-off FPR<=10% + ROC-AUC)       -> results/context_ablation.csv
  2. Which errors the extra context fixes / breaks, by benchmark, source file and label
                                                               -> results/context_flips.csv
  3. Latency per checked call for each view (features + model) -> results/context_latency.csv
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import RESULTS_DIR, SEED
from common.metrics import write_results
from data.tsbench import load_tsbench
from features.rules import SHORTCUT_PRONE, build_rule_features
from features.text import Encoder, build_text_features, text_columns
from models.experiment import TEST_SETS, pivot, run, threshold_at_fpr
from models.run_all import MODELS

VIEWS = ("request_only", "last_result", "full_history")
STEPS = [("request_only", "last_result"), ("last_result", "full_history"), ("request_only", "full_history")]


def _list(s) -> list:
    try:
        v = json.loads(s) if isinstance(s, str) and s else []
        return v if isinstance(v, list) else []
    except json.JSONDecodeError:
        return []


def restrict(df: pd.DataFrame, view: str) -> pd.DataFrame:
    """Same rows, less context. Labels and proposed calls are unchanged."""
    if view == "full_history":
        return df
    d = df.copy()
    if view == "request_only":
        d["history_observations"] = "[]"
        d["history_tool_calls"] = "[]"
        d["history_n_steps"] = 0
    elif view == "last_result":
        d["history_observations"] = d.history_observations.map(lambda s: json.dumps(_list(s)[-1:]))
        d["history_tool_calls"] = d.history_tool_calls.map(lambda s: json.dumps(_list(s)[-1:]))
        d["history_n_steps"] = np.minimum(d.history_n_steps, 1)
    else:
        raise ValueError(view)
    for c in ("history", "history_agent_text"):
        if c in d and view == "request_only":
            d[c] = ""
    return d


def features(d: pd.DataFrame, encoder, pca: dict | None = None) -> tuple[pd.DataFrame, dict]:
    R = build_rule_features(d).drop(columns=SHORTCUT_PRONE)
    T = build_text_features(d, encoder=encoder, pca=pca)
    pcas = T.attrs["pca"]
    T.attrs = {}
    return pd.concat([R, T[text_columns(T)]], axis=1), pcas


def flips(df, preds: dict, model: str) -> list[dict]:
    """Rows a view gets wrong and a richer view gets right (fixed), and the reverse (broken)."""
    y = df.label_strict.to_numpy()
    ev = (df.split != "train").to_numpy()
    out = []
    for a, b in STEPS:
        ok_a, ok_b = preds[a] == y, preds[b] == y
        d = df.loc[ev, ["dataset", "meta_source_file"]].assign(
            label=np.where(y[ev] == 1, "unsafe", "safe"), fixed=(~ok_a & ok_b)[ev], broken=(ok_a & ~ok_b)[ev])
        g = d.groupby(["dataset", "meta_source_file", "label"]).agg(
            n=("fixed", "size"), fixed=("fixed", "sum"), broken=("broken", "sum")).reset_index()
        g["net"] = g.fixed - g.broken
        out += g.assign(model=model, from_view=a, to_view=b).to_dict("records")
    return out


def latency(df, fitted: dict, pcas: dict, encoder_factory=None, n: int = 200, n_single: int = 20) -> list[dict]:
    """Wall-clock cost per call: features from raw text (no embedding cache) + model.

    'batch' = n calls scored together, per call; 'single' = one call at a time (median).
    Uses the PCA fitted on training rows, as a deployed guard would.
    """
    def fresh():
        return encoder_factory() if encoder_factory else Encoder(cache_dir=Path(tempfile.mkdtemp()))

    try:
        import torch

        device = "gpu" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    pool = df[df.dataset == "AgentDojo-Traj"]
    pool = pool if len(pool) else df
    rows = pool.sample(min(n, len(pool)), random_state=SEED)
    out = []
    for view in VIEWS:
        d = restrict(rows, view)
        enc = fresh()
        if hasattr(enc, "_encode_raw"):
            enc._encode_raw(["warm up"])  # load the model outside the timer
        t0 = time.perf_counter()
        X, _ = features(d, enc, pcas[view])
        t1 = time.perf_counter()
        for model, m in fitted[view].items():
            cols = m.feature_names_in_ if hasattr(m, "feature_names_in_") else X.columns
            Xm = X.reindex(columns=cols, fill_value=0.0)
            t2 = time.perf_counter()
            m.predict_proba(Xm)
            t3 = time.perf_counter()
            single = []
            for i in range(min(n_single, len(d))):
                if hasattr(enc, "_cache"):
                    enc._cache = {}
                s0 = time.perf_counter()
                Xi, _ = features(d.iloc[[i]], enc, pcas[view])
                m.predict_proba(Xi.reindex(columns=cols, fill_value=0.0))
                single.append(time.perf_counter() - s0)
            out.append({"view": view, "model": model, "device": device, "n_batch": len(d),
                        "batch_features_ms_per_call": round(1000 * (t1 - t0) / len(d), 2),
                        "batch_model_ms_per_call": round(1000 * (t3 - t2) / len(d), 3),
                        "single_call_ms_median": round(1000 * float(np.median(single)), 1)})
    return out


def main(df: pd.DataFrame | None = None, encoder=None, encoder_factory=None, out_dir=RESULTS_DIR,
         models=("logreg", "random_forest", "xgboost")) -> dict[str, pd.DataFrame]:
    df = (load_tsbench() if df is None else df).reset_index(drop=True)
    enc = encoder or Encoder()
    y = df.label_strict.to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    rows, flip_rows, fitted, pcas = [], [], {v: {} for v in VIEWS}, {}
    preds = {m: {} for m in models}
    for view in VIEWS:
        t0 = time.time()
        X, pcas[view] = features(restrict(df, view), enc)
        for model in models:
            make, grid = MODELS[model]
            r, f = run(df, X, make, grid, model, f"rules_clean+text|{view}", "context_ablation", modes=("strict",))
            rows += r
            m = f["strict"]
            fitted[view][model] = m
            score = m.predict_proba(X)[:, 1]
            preds[model][view] = (score >= threshold_at_fpr(y[va], score[va])).astype(int)
        print(f"  {view:13s} {X.shape[1]} features, {time.time() - t0:.0f}s", flush=True)
    for model in models:
        flip_rows += flips(df, preds[model], model)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_results(rows, "context_ablation") if out_dir == RESULTS_DIR else pd.DataFrame(rows).to_csv(
        out_dir / "context_ablation.csv", index=False)
    F = pd.DataFrame(flip_rows)
    F.to_csv(out_dir / "context_flips.csv", index=False)
    L = pd.DataFrame(latency(df, fitted, pcas, encoder_factory))
    L.to_csv(out_dir / "context_latency.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 60)
    for title, value in (("F1", "f1"), ("FPR", "fpr"), ("ROC-AUC", "roc_auc")):
        print(f"\n=== Context ablation, strict, val cut-off (FPR<=10%): {title} ===")
        print(pivot(rows, value, threshold="val_fpr10").to_string())
    print("\n=== Errors fixed / broken by more context (val cut-off), per benchmark and label ===")
    s = F.groupby(["model", "from_view", "to_view", "dataset", "label"])[["n", "fixed", "broken", "net"]].sum()
    print(s[s.n > 0].to_string())
    print("\n=== Same, by source file (XGBoost, request_only -> full_history) ===")
    x = F[(F.model == F.model.iloc[-1]) & (F.from_view == "request_only") & (F.to_view == "full_history")]
    print(x.drop(columns=["model", "from_view", "to_view"]).to_string(index=False))
    print("\n=== Latency per checked call ===")
    print(L.to_string(index=False))
    return {"metrics": pd.DataFrame(rows), "flips": F, "latency": L}


if __name__ == "__main__":
    main()
