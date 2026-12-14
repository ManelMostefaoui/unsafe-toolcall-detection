"""Write the shared 200-row development sample (committed to git).

    python -m data.make_sample

Stratified by dataset x raw label, and guaranteed to include rows without a
tool call, so teammates can develop features/models before the full run.
"""
from __future__ import annotations

import pandas as pd

from common.config import SAMPLE_DIR, SEED
from data.tsbench import load_tsbench

N_TOTAL = 200
N_NO_CALL = 10
OUT = SAMPLE_DIR / "tsbench_sample200.parquet"


def make_sample(df: pd.DataFrame, n_total: int = N_TOTAL, n_no_call: int = N_NO_CALL) -> pd.DataFrame:
    no_call = df[~df.has_tool_call].sample(n=min(n_no_call, (~df.has_tool_call).sum()), random_state=SEED)
    rest = df.drop(no_call.index)
    strata = rest.groupby(["dataset", "label_raw"])
    n_left = n_total - len(no_call)
    per = min(n_left // strata.ngroups, int(strata.size().min()))
    picked = strata.sample(n=per, random_state=SEED)
    remaining = rest.drop(picked.index)
    top_up = remaining.sample(n=n_left - len(picked), random_state=SEED)
    out = pd.concat([no_call, picked, top_up]).sort_values("row_id").reset_index(drop=True)
    assert len(out) == n_total and out.row_id.is_unique
    return out


if __name__ == "__main__":
    s = make_sample(load_tsbench())
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    s.to_parquet(OUT, index=False)
    print(f"wrote {len(s)} rows -> {OUT}")
    print(s.groupby(["dataset", "label_raw"]).size().unstack(fill_value=0))
    print("no tool call:", int((~s.has_tool_call).sum()))
