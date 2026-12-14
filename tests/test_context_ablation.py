"""Context ablation on the 200-row sample (fake encoder, temp output dir)."""
import json

import pandas as pd
from test_pipeline_smoke import SAMPLE, FakeEncoder


def test_restrict_views():
    from models.context_ablation import restrict

    df = pd.read_parquet(SAMPLE)
    long = df[df.history_observations.map(lambda s: len(json.loads(s or "[]")) > 1)]
    assert len(long)
    r = restrict(long, "request_only")
    assert (r.history_observations == "[]").all() and (r.history_n_steps == 0).all()
    last = restrict(long, "last_result")
    assert last.history_observations.map(lambda s: len(json.loads(s))).eq(1).all()
    assert (restrict(long, "full_history") is long) and (r.tool_args == long.tool_args).all()


def test_context_ablation_on_sample(tmp_path):
    from models import context_ablation as ca

    df = pd.read_parquet(SAMPLE).reset_index(drop=True)
    res = ca.main(df, encoder=FakeEncoder(), encoder_factory=FakeEncoder, out_dir=tmp_path,
                  models=("logreg", "xgboost"))
    assert set(res["latency"].view) == set(ca.VIEWS)
    assert {"fixed", "broken", "net"} <= set(res["flips"].columns)
    assert (tmp_path / "context_ablation.csv").exists()
