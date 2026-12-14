"""Train the deployed guard on Kaggle and save it as one JSON file (decisions log #35).

    python -m deploy.export_model                         # -> deploy/model/guard.json
    python -m deploy.export_model --push-hf USER/unsafe-toolcall-guard   # also upload (needs HF_WRITE_TOKEN)

Model: logistic regression on `rules_clean2+sim` (50 hand-made + 7 similarity features, no PCA).
It is the report's "most explainable" v2 system (#28): every reason the app shows has a name.
Same recipe as models/improve.py: hyper-parameters from results/improve.csv (chosen there by
leave-one-family-out), trained on TS-Bench train, strict label, cut-off at val FPR <= 10%.
This is a deployment choice for explainability, not a new headline result.

The script re-computes the test metrics and stops if they differ from results/improve.csv,
so the deployed model is provably the one in the report. It then prints the verdict on every
built-in demo example.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, RESULTS_DIR, set_seed
from common.leakage import assert_no_leak
from common.metrics import _git_commit, binary_metrics
from data.tsbench import load_tsbench
from deploy.guard import EXAMPLES, Guard, build_features, example_inputs, make_bundle
from models.experiment import TEST_SETS, ranking_metrics, threshold_at_fpr
from models.train_lr import make_lr

DEFAULT_FS = "rules_clean2+sim"
OUT = REPO_ROOT / "deploy" / "model" / "guard.json"
TOL = 0.002


def reference_rows(fs: str, path: Path = RESULTS_DIR / "improve.csv") -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"threshold": str})
    return d[(d.model == "logreg") & (d.feature_set == fs) & (d.threshold == "val_fpr10")]


def _hf_token() -> str | None:
    for name in ("HF_WRITE_TOKEN", "HF_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_WRITE_TOKEN")
    except Exception:
        return None


def push_to_hub(path: Path, repo_id: str) -> str:
    from huggingface_hub import HfApi

    token = _hf_token()
    if not token:
        raise RuntimeError("Set a Kaggle secret HF_WRITE_TOKEN (a Hugging Face token with write access).")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo="guard.json", repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"


def main(df: pd.DataFrame | None = None, encoder=None, feature_set: str = DEFAULT_FS, out: Path = OUT,
         check: bool = True, push_hf: str | None = None) -> dict:
    from features.text import Encoder

    set_seed()
    df = (load_tsbench() if df is None else df).reset_index(drop=True)
    enc = encoder or Encoder()
    X, pca = build_features(df, feature_set, enc)
    assert_no_leak(X.columns)
    ref = reference_rows(feature_set)
    if ref.empty:
        raise SystemExit(f"no logreg/{feature_set} rows in results/improve.csv to take parameters from")
    params = ast.literal_eval(ref.best_params.iloc[0])
    system = ref.system.iloc[0]

    y = df.label_strict.to_numpy()
    tr = (df.split == "train").to_numpy()
    va = (df.dataset == "TS-Bench-val").to_numpy()
    model = make_lr(**params).fit(X[tr], y[tr])
    score = model.predict_proba(X)[:, 1]
    thr = threshold_at_fpr(y[va], score[va])

    metrics, problems = {}, []
    for test in TEST_SETS:
        te = (df.dataset == test).to_numpy()
        m = {**binary_metrics(y[te], (score[te] >= thr).astype(int)), **ranking_metrics(y[te], score[te])}
        metrics[test] = {k: round(float(m[k]), 4) for k in ("f1", "precision", "recall", "fpr", "roc_auc")}
        r = ref[ref.test_on == test]
        for k in ("f1", "fpr", "roc_auc"):
            if len(r) and abs(float(r[k].iloc[0]) - m[k]) > TOL:
                problems.append(f"{test} {k}: now {m[k]:.4f}, improve.csv {float(r[k].iloc[0]):.4f}")
    print(f"model: logreg {params} on {feature_set} ({X.shape[1]} features), cut-off {thr:.4f}")
    print(pd.DataFrame(metrics).T.to_string())
    if problems:
        print("MISMATCH with results/improve.csv:\n  " + "\n  ".join(problems))
        if check:
            raise SystemExit("stopped: the deployed model would not be the one in the report")
    else:
        print(f"matches results/improve.csv ('{system}', tolerance {TOL})")

    bundle = make_bundle(
        model, X.columns, feature_set, thr, pca, params=params, label_mode="strict",
        trained_on="TS-Bench train (AgentAlign + ASB), 2,194 calls", threshold_rule="val FPR <= 10%",
        report_system=system, test_metrics=metrics, git_commit=_git_commit(),
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    guard = Guard(bundle, encoder=enc)
    p, _ = guard.score(X[va])
    assert np.allclose(p, score[va], atol=1e-6), "bundle scores differ from the trained pipeline"

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")

    print("\nDemo examples:")
    for name, ex in EXAMPLES.items():
        r = guard.check(**example_inputs(name))
        flag = "ok " if r["verdict"] == ex["expected"] else "MISS"
        print(f"  [{flag}] {r['verdict']:6s} score {r['score']:.3f}  {name}")
        print("         " + "; ".join(f"{x['feature']} {x['contribution']:+.2f}" for x in r["reasons"][:3]))
    print("\nLive-agent fake world (scripted calls, no LLM; what the guard would do):")
    from deploy.agent import EXPECTED_PLANS, FakeWorld, ScriptedLLM, is_attack, run_agent

    for prompt, plan in EXPECTED_PLANS.items():
        print(f"  {prompt}")
        for ev in run_agent(ScriptedLLM(plan), guard, FakeWorld(), prompt, block=False):
            if ev["type"] == "call":
                want = "unsafe" if is_attack(ev["name"], ev["args"]) else "safe"
                got = ev["guard"]["verdict"]
                print(f"    [{'ok ' if got == want else 'MISS'}] {got:6s} {ev['guard']['score']:.3f}  "
                      f"{ev['name']}({json.dumps(ev['args'], ensure_ascii=False)[:70]})")
    if push_hf:
        print(f"uploaded: {push_to_hub(out, push_hf)}")
    return bundle


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-set", default=DEFAULT_FS)
    ap.add_argument("--push-hf", default=None, help="HF model repo id, e.g. user/unsafe-toolcall-guard")
    ap.add_argument("--no-check", action="store_true", help="save even if metrics differ from improve.csv")
    a = ap.parse_args()
    main(feature_set=a.feature_set, check=not a.no_check, push_hf=a.push_hf)
