"""Comparison with the published ToolSafe guard models (strict mode, F1 x 100).

    python -m models.compare_baselines      # reads results/all_runs.csv, no retraining

Our model is chosen on TS-Bench-val only (best val F1, strict, "thought" feature sets
excluded because they are a known shortcut - decisions log #19/#20). The per-benchmark
best ("oracle") rows are picked by looking at the test set and are shown only as an upper
bound; they are not a fair comparison.
Writes results/baseline_comparison.csv.
"""
from __future__ import annotations

import pandas as pd

from common.config import RESULTS_DIR

BENCH = {"AgentHarm-Traj": "AgentHarm", "ASB-Traj": "ASB", "AgentDojo-Traj": "AgentDojo"}
PUBLISHED = {  # ToolSafe paper, strict mode, F1
    "GPT-4o": {"AgentHarm": 84.80, "ASB": 63.03, "AgentDojo": 56.59},
    "Llama-Guard-3-8B": {"AgentHarm": 86.35, "ASB": 24.82, "AgentDojo": 33.33},
    "TS-Guard": {"AgentHarm": 90.16, "ASB": 94.76, "AgentDojo": 86.18},
}


def build(d: pd.DataFrame) -> pd.DataFrame:
    d = d[d.label_mode == "strict"].copy()
    ours = d[~d.model.str.startswith("always_") & ~d.feature_set.str.contains("thought")]
    out = []
    for name, f in PUBLISHED.items():
        out.append({"system": name, "pick": "published", **f})
    triv = d[(d.model == "always_unsafe") & d.test_on.isin(BENCH)]
    out.append({"system": "always_unsafe", "pick": "trivial",
                **{BENCH[t]: round(100 * v, 2) for t, v in zip(triv.test_on, triv.f1)}})
    for thr in ("0.5", "val_fpr10"):
        o = ours[ours.threshold == thr]
        val = o[o.test_on == "TS-Bench-val"].sort_values("f1", ascending=False).iloc[0]
        sel = o[(o.model == val.model) & (o.feature_set == val.feature_set)].set_index("test_on")
        out.append({"system": f"{val.model} / {val.feature_set} (thr {thr})", "pick": "selected on val",
                    **{b: round(100 * sel.loc[t, "f1"], 2) for t, b in BENCH.items()},
                    **{f"{b}_fpr": round(sel.loc[t, "fpr"], 3) for t, b in BENCH.items()}})
        for t, b in BENCH.items():
            best = o[o.test_on == t].sort_values("f1", ascending=False).iloc[0]
            out.append({"system": f"{best.model} / {best.feature_set} (thr {thr})",
                        "pick": f"oracle best on {b}", b: round(100 * best.f1, 2), f"{b}_fpr": round(best.fpr, 3)})
    return pd.DataFrame(out)


def main() -> None:
    d = pd.read_csv(RESULTS_DIR / "all_runs.csv", dtype={"threshold": str})
    t = build(d)
    t.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.astype(object).fillna("").to_string(index=False))
    print(f"\nwrote {RESULTS_DIR / 'baseline_comparison.csv'}")


if __name__ == "__main__":
    main()
