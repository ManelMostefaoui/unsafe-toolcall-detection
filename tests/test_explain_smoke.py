"""Smoke tests for the explain scripts on the 200-row sample (fake encoder, temp output dirs)."""
import pandas as pd
from test_pipeline_smoke import SAMPLE, FakeEncoder


def test_diagnose_on_sample(tmp_path):
    from explain import diagnose

    df = pd.read_parquet(SAMPLE).reset_index(drop=True)
    res = diagnose.main(df, encoder=FakeEncoder(), out_dir=tmp_path)
    assert {"train_all", "AgentHarm", "AgentDojo"} <= set(res["univariate_auc"].columns)
    assert len(res["within_family_auc"]) == len(diagnose.EXPLAINED)
    assert (tmp_path / "shortcut_toolname.csv").exists()


def test_shap_on_sample(tmp_path):
    from explain import shap_analysis

    df = pd.read_parquet(SAMPLE).reset_index(drop=True)
    res = shap_analysis.main(df, encoder=FakeEncoder(), out_dir=tmp_path, fig_dir=tmp_path / "fig", n_max=30)
    assert res["shap_global"].mean_abs_shap.notna().all()
    assert len(res["shap_cases"]) > 0 and res["error_breakdown"] is not None
    assert any((tmp_path / "fig").glob("*.png"))
