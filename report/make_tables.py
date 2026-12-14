"""Build report/tables.md from the committed results/*.csv (no retraining, no hand-copied numbers).

    python -m report.make_tables

Each table says which CSV it came from. A missing CSV is listed at the top instead of
failing, so this can be re-run as results arrive.
"""
from __future__ import annotations

import pandas as pd

from common.config import REPORT_DIR, RESULTS_DIR

BENCH = ["TS-Bench-val", "AgentHarm-Traj", "ASB-Traj", "AgentDojo-Traj"]
OUT = REPORT_DIR / "tables.md"


def md(df: pd.DataFrame, digits: int = 3) -> str:
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    df = df.round(digits).astype(object).where(df.notna(), "")
    cols = [str(c) if not isinstance(c, tuple) else " / ".join(map(str, c)) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def read(name: str, missing: list[str], **kw) -> pd.DataFrame | None:
    p = RESULTS_DIR / f"{name}.csv"
    if not p.exists():
        missing.append(f"{name}.csv")
        return None
    return pd.read_csv(p, **kw)


def pv(d: pd.DataFrame, value: str, mode: str, thr: str) -> pd.DataFrame:
    d = d[(d.label_mode == mode) & d.threshold.isin([thr, "-", "argmax"])]
    t = d.pivot_table(index=["model", "feature_set"], columns="test_on", values=value, aggfunc="first", sort=False)
    return t.reindex(columns=[c for c in BENCH if c in t.columns])


def main() -> None:
    missing: list[str] = []
    out: list[str] = []

    def section(title: str, src: str, body: str, note: str = "") -> None:
        out.append(f"## {title}\n*Source: `results/{src}`*{'  ' + note if note else ''}\n\n{body}\n")

    a = read("all_runs", missing, dtype={"threshold": str})
    if a is not None:
        for title, v, mode, thr in [
            ("Strict F1, cut-off 0.5", "f1", "strict", "0.5"),
            ("Strict FPR, cut-off 0.5", "fpr", "strict", "0.5"),
            ("Strict ROC-AUC", "roc_auc", "strict", "0.5"),
            ("Strict F1, cut-off chosen on val (FPR <= 10%)", "f1", "strict", "val_fpr10"),
            ("Strict FPR, cut-off chosen on val (FPR <= 10%)", "fpr", "strict", "val_fpr10"),
            ("Loose F1, cut-off 0.5", "f1", "loose", "0.5"),
            ("3-class macro F1", "macro_f1", "3class", "argmax"),
        ]:
            section(title, "all_runs.csv", md(pv(a, v, mode, thr)))
    b = read("baseline_comparison", missing)
    if b is not None:
        section("Comparison with published guards (strict F1 x 100)", "baseline_comparison.csv", md(b, 2),
                "Oracle rows pick the model on the test set: upper bound only.")
    c = read("context_ablation", missing, dtype={"threshold": str})
    if c is not None:
        for v in ("f1", "fpr", "roc_auc"):
            section(f"Context ablation: {v} (strict, val cut-off)", "context_ablation.csv",
                    md(pv(c, v, "strict", "val_fpr10")))
    lat = read("context_latency", missing)
    if lat is not None:
        section("Latency per checked call", "context_latency.csv", md(lat, 2))
    im = read("improve", missing, dtype={"threshold": str})
    if im is not None:
        v = im[im.threshold.isin(["val_fpr10", "-"])].copy()
        v["f1 [95% CI]"] = [f"{a:.3f} [{b:.3f}-{c:.3f}]" for a, b, c in zip(v.f1, v.f1_ci_lo, v.f1_ci_hi)]
        v["roc_auc [95% CI]"] = [f"{a:.3f} [{b:.3f}-{c:.3f}]" for a, b, c in zip(v.roc_auc, v.auc_ci_lo, v.auc_ci_hi)]
        for col in ("f1 [95% CI]", "fpr", "roc_auc [95% CI]"):
            section(f"v2 improvements: {col} (strict, val cut-off)", "improve.csv",
                    md(v.pivot_table(index=["system", "feature_set"], columns="test_on", values=col,
                                     aggfunc="first", sort=False).reindex(columns=BENCH)),
                    "Post-hoc (log #27); v1 rows re-scored in the same run.")
    lo = read("improve_lofo", missing)
    if lo is not None:
        s_ = lo[lo.stage == "single_model"].groupby(["feature_set", "model"]).lofo_auc.max().unstack()
        section("Leave-one-family-out ROC-AUC (model selection without test data)", "improve_lofo.csv", md(s_))
    t = read("tracesafe", missing, dtype={"threshold": str})
    if t is not None:
        t = t[t.threshold.isin(["val_fpr10", "-"])]
        for v in ("f1", "fpr", "roc_auc"):
            section(f"TraceSafe: {v} per slice (strict, val cut-off)", "tracesafe.csv",
                    md(t.pivot_table(index=["model", "feature_set"], columns="slice", values=v,
                                     aggfunc="first", sort=False)))
    tc = read("tracesafe_by_category", missing)
    if tc is not None:
        h = tc[(tc.model == "xgboost") & (tc.feature_set == "rules_clean+text")]
        section("TraceSafe per category (val-selected XGB rules_clean+text)", "tracesafe_by_category.csv",
                md(h[["category", "n_mutated", "share_identical_inputs", "recall_val_fpr10", "fpr_on_originals_val_fpr10",
                      "paired_roc_auc", "mean_score_mutated", "mean_score_original"]]))
    g = read("shap_global", missing)
    if g is not None:
        s = g.groupby(["model", "test_on", "group"]).mean_abs_shap.sum()
        s = (s / s.groupby(level=[0, 1]).transform("sum")).unstack(["model", "test_on"])
        section("SHAP importance share by feature group", "shap_global.csv", md(s, 2))
    w = read("within_family_auc", missing)
    if w is not None:
        section("ROC-AUC within one training family (source-recognition check)", "within_family_auc.csv", md(w))
    sh = read("shortcut_toolname", missing)
    if sh is not None:
        section("Shortcut demo: tool-name one-hot", "shortcut_toolname.csv", md(sh))

    head = "# Result tables (generated by `python -m report.make_tables`; do not edit by hand)\n\n"
    if missing:
        head += "**Not yet committed:** " + ", ".join(f"`{m}`" for m in missing) + "\n\n"
    OUT.write_text(head + "\n".join(out))
    print(f"wrote {OUT} ({len(out)} tables; missing: {missing or 'none'})")


if __name__ == "__main__":
    main()
