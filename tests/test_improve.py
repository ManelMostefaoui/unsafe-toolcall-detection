"""v2 improvements on the 200-row sample (fake encoder, temp output dir)."""
import numpy as np
import pandas as pd
from test_pipeline_smoke import SAMPLE, FakeEncoder

from common.metrics import bootstrap_ci


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = np.clip(y * 0.6 + rng.random(400) * 0.6, 0, 1)
    ci = bootstrap_ci(y, s, 0.5, n_boot=200)
    assert ci["f1_ci_lo"] < ci["f1_ci_hi"] and ci["auc_ci_lo"] < ci["auc_ci_hi"] <= 1


def test_improve_on_sample(tmp_path):
    from models import improve

    df = pd.read_parquet(SAMPLE)
    res = improve.main(df, encoder=FakeEncoder(), out_dir=tmp_path)
    r = res["results"]
    assert {"v2 LOFO-selected", "v2 two-head (max)", "v1 val-selected", "always_unsafe"} <= set(r.system)
    assert r[r.system != "always_unsafe"].f1_ci_lo.notna().all()
    assert (tmp_path / "improve.csv").exists() and (tmp_path / "improve_lofo.csv").exists()
    X = improve.feature_sets(df, FakeEncoder(), ["rules_clean2+sim"])["rules_clean2+sim"]
    assert not any(c.startswith("emb_") for c in X.columns) and "tooldesc_access" not in X.columns
