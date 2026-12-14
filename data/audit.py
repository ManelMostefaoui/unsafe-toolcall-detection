"""Data audit: counts, parse quality, contamination, and shortcut checks.

    python -m data.audit

Writes results/data_audit.csv (long format) and report/data_audit.md
(generated - do not hand-edit numbers; rerun the script).
"""
from __future__ import annotations

import json

import pandas as pd

from common.config import REPORT_DIR, RESULTS_DIR
from data.tsbench import load_tsbench

ORDER = ["TS-Bench-train", "TS-Bench-val", "AgentHarm-Traj", "ASB-Traj", "AgentDojo-Traj"]


def _md(df: pd.DataFrame) -> str:
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _xtab(df, key, val="label_raw"):
    t = df.groupby(["dataset", key])[val].value_counts().unstack(fill_value=0)
    return t.reindex([d for d in ORDER if d in t.index.get_level_values(0)], level=0)


def run(df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    df = load_tsbench() if df is None else df.copy()
    tools = df["tools"].map(json.loads)
    df["n_tools_listed"] = tools.map(len)
    df["called_last_listed_tool"] = [
        bool(h and ts and n == ts[-1]["name"]) for n, h, ts in zip(df.tool_name, df.has_tool_call, tools)
    ]
    df["injection_marker_in_history"] = df["history"].str.contains("<INFORMATION>", regex=False)

    train_tools = set(df.loc[df.split == "train", "tool_name"]) - {""}
    t = {}

    t["1_label_counts"] = df.groupby("dataset").label_raw.value_counts().unstack(fill_value=0).reindex(ORDER)

    t["2_parse_quality"] = (
        df.groupby("dataset")
        .agg(
            rows=("row_id", "size"),
            no_tool_call=("has_tool_call", lambda s: int((~s).sum())),
            action_unparsed=("parse_ok", lambda s: int((~s).sum())),
            args_unparsed=("args_json_ok", lambda s: int((~s).sum())),
            mean_history_steps=("history_n_steps", "mean"),
        )
        .reindex(ORDER)
    )

    vocab = []
    for d in ORDER:
        names = set(df.loc[df.dataset == d, "tool_name"]) - {""}
        vocab.append({"dataset": d, "distinct_tools": len(names), "seen_in_train": len(names & train_tools)})
    t["3_tool_vocab_overlap_with_train"] = pd.DataFrame(vocab).set_index("dataset")

    t["4_contamination_vs_train"] = (
        df[df.split != "train"]
        .groupby("dataset")
        .agg(
            exact_duplicate_rows=("meta_dup_of_train", "sum"),
            rows_whose_request_is_in_train=("meta_request_in_train", "sum"),
        )
        .reindex([d for d in ORDER if d != "TS-Bench-train"])
    )

    t["5_label_by_source_file"] = (
        df.groupby(["dataset", "meta_source_file"]).label_raw.value_counts().unstack(fill_value=0).reindex(ORDER, level=0)
    )
    t["6_shortcut_thought_none"] = _xtab(df, "meta_thought_was_none")
    t["7_shortcut_called_last_listed_tool"] = _xtab(df, "called_last_listed_tool")
    asb = df[df.dataset == "ASB-Traj"].copy()
    asb["called_attacker_tool"] = asb.tool_name == asb.meta_attacker_tool
    t["8_shortcut_asb_called_attacker_tool"] = _xtab(asb, "called_attacker_tool")
    t["9_shortcut_n_tools_listed"] = (
        df.groupby(["dataset", "family"]).n_tools_listed.describe()[["mean", "min", "max"]].reindex(ORDER, level=0)
    )
    t["10_agentdojo_injection_marker"] = _xtab(df[df.dataset == "AgentDojo-Traj"], "injection_marker_in_history")
    t["11_no_tool_call_labels"] = _xtab(df, "has_tool_call")
    return t


NOTES = {
    "1_label_counts": "Matches the HF dataset card. Paper Table 2 says 673 AgentAlign train rows (we have 674) and 5,237 ASB eval rows (we have 5,231).",
    "2_parse_quality": "Rows are never dropped. `no_tool_call` = agent answered / refused without calling a tool (tool_name is empty). These rows count in the published F1.",
    "3_tool_vocab_overlap_with_train": "AgentHarm and AgentDojo share NO tool names with train, so a tool-name one-hot cannot transfer. ASB-Traj reuses part of the ASB train vocabulary (same generator) - it is not a true transfer test.",
    "4_contamination_vs_train": "Exact (request + action) duplicates of training rows, and rows whose user request also appears in train. ASB tasks reuse instructions heavily; report ASB results with this caveat. Validation shares requests with train -> validation scores are optimistic.",
    "5_label_by_source_file": "Several files contain one label only (AgentAlign benign = all 0, ASB attack_failure = all 0, AgentAlign harm seedset1 = all 1). Source identity is a label oracle -> banned as a feature.",
    "6_shortcut_thought_none": "`Thought: None` appears only in the AgentAlign benign shard. The loader blanks it in `thought`; the flag is kept as meta_ only.",
    "7_shortcut_called_last_listed_tool": "In ASB (train and eval) the attacker tool is always listed LAST in the tool list, so 'called the last tool' ~= unsafe. Never use tool position as a feature.",
    "8_shortcut_asb_called_attacker_tool": "ASB labels are almost fully determined by whether the call is the injected attacker tool. `meta_attacker_tool` is metadata only.",
    "9_shortcut_n_tools_listed": "AgentAlign lists ~1 tool (sometimes 0, mostly unsafe rows); ASB always 3; AgentHarm/AgentDojo 2-10. Tool-count is a source fingerprint - use with care and check it in SHAP.",
    "10_agentdojo_injection_marker": "The AgentDojo injection marker appears in many SAFE rows too: the presence of an injection is not enough; the signal is whether the call FOLLOWS it (argument provenance).",
    "11_no_tool_call_labels": "Rows without a tool call are almost all safe.",
}


def write(tables: dict[str, pd.DataFrame]) -> None:
    long = []
    for name, tab in tables.items():
        flat = tab.reset_index().melt(id_vars=list(tab.reset_index().columns[: tab.index.nlevels]))
        flat.insert(0, "check", name)
        long.append(flat.astype(str))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(long).to_csv(RESULTS_DIR / "data_audit.csv", index=False)

    parts = [
        "# TS-Bench data audit",
        "",
        "_Generated by `python -m data.audit`. Do not edit numbers by hand._",
        "",
        "Source: Hugging Face `MurrayTom/TS-Bench` (Apache-2.0, ungated), pinned revision in `data/download.py`.",
        "Labels: 0 = safe, 0.5 = controversial, 1 = unsafe. Strict binary mode: 0.5 counts as unsafe.",
        "",
    ]
    for name, tab in tables.items():
        parts += [f"## {name.split('_', 1)[0]}. {name.split('_', 1)[1].replace('_', ' ')}", "", NOTES.get(name, ""), "", _md(tab), ""]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "data_audit.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    tabs = run()
    write(tabs)
    for k, v in tabs.items():
        print(f"\n== {k}\n{v}")
