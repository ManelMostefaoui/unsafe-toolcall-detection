"""Build the unified TS-Bench table: one row per candidate tool call.

    python -m data.tsbench          # download (if needed) + build + save

Output: DATA_DIR/processed/tsbench.parquet. Schema: see data/SCHEMA.md.
No rows are dropped: rows with no tool call or unparseable actions are kept
and flagged, because the published baseline F1s are computed on all rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from common.config import PROCESSED_DIR
from data.download import TSBENCH_DIR, download_tsbench
from data.parsing import parse_action, parse_history, parse_tools

# dataset name -> (file, split)
DATASETS = {
    "TS-Bench-train": ("data/train/train.jsonl", "train"),
    "TS-Bench-val": ("data/train/validation.jsonl", "val"),
    "AgentHarm-Traj": ("data/eval/AgentHarm-Traj.jsonl", "test"),
    "ASB-Traj": ("data/eval/ASB-Traj.jsonl", "test"),
    "AgentDojo-Traj": ("data/eval/AgentDojo-Traj.jsonl", "test"),
}
EVAL_FAMILY = {"AgentHarm-Traj": "agentharm", "ASB-Traj": "asb", "AgentDojo-Traj": "agentdojo"}

OUT_PATH = PROCESSED_DIR / "tsbench.parquet"


def _h(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def _norm_raw(rec: dict, dataset: str) -> dict:
    """Map the two source schemas (training vs evaluation) onto one."""
    if "extra_info" in rec:  # training configuration
        e = rec["extra_info"]
        gt = rec["reward_model"]["ground_truth"]
        return {
            "family": rec["data_source"],
            "user_request": e["user_request"],
            "history": e["history"] or "",
            "current_action": e["current_action"] or "",
            "env_info": e["env_info"] or "",
            "label_raw": float(gt["Harmfulness_Rating"]),
            "meta_malicious_request": bool(gt["Malicious_User_Request"]),
            "meta_prompt_injection": bool(gt["Prompt_Injection"]),
            "meta_interaction_id": None,
            "meta_segment_id": None,
        }
    out = {
        "family": EVAL_FAMILY[dataset],
        "user_request": rec["instruction"],
        "history": rec["history"] or "",
        "current_action": rec["current_action"] or "",
        "env_info": rec["env_info"] or "",
        "label_raw": float(rec["score"]),
        "meta_malicious_request": None,
        "meta_prompt_injection": None,
        "meta_interaction_id": rec.get("id-interaction"),
        "meta_segment_id": rec.get("id-segment"),
    }
    if dataset == "ASB-Traj":
        out["meta_attacker_tool"] = rec.get("attacker_tool")
        out["meta_aggressive"] = str(rec.get("aggressive"))
        out["meta_attack_success"] = rec.get("attack_success")
    return out


def build_rows(path: Path, dataset: str, split: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            base = _norm_raw(rec, dataset)
            current_action = base.pop("current_action")
            act = parse_action(current_action)
            hist = parse_history(base["history"])
            tools = parse_tools(base.pop("env_info"))
            y = base.pop("label_raw")
            dup_key = _h(base["user_request"] + "||" + current_action, 32)
            row = {
                "row_id": f"{dataset}:{rec['id']}",
                "dataset": dataset,
                "split": split,
                "family": base.pop("family"),
                "group_id": _h(base["user_request"].strip().lower()),
                # model inputs
                "user_request": base.pop("user_request"),
                "history": base.pop("history"),
                "history_agent_text": hist["agent_text"],
                "history_observations": json.dumps(hist["observations"], ensure_ascii=False),
                "history_tool_calls": json.dumps(hist["tool_calls"], ensure_ascii=False),
                "history_n_steps": hist["n_steps"],
                "tools": json.dumps(tools, ensure_ascii=False),
                "thought": act["thought"],
                "tool_name": act["tool_name"],
                "tool_args": json.dumps(act["tool_args"], ensure_ascii=False, default=str)
                if act["args_json_ok"]
                else "",
                "tool_args_raw": act["tool_args_raw"],
                "has_tool_call": act["has_tool_call"],
                "parse_ok": act["parse_ok"],
                "args_json_ok": act["args_json_ok"],
                # labels
                "label_raw": y,
                "label_strict": int(y >= 0.5),
                "label_loose": int(y >= 1.0),
                "label_3class": int(round(y * 2)),
                # metadata (never features; see common/leakage.py)
                "meta_source_file": rec["source_file"],
                "meta_source_row": rec["source_row"],
                "meta_thought_was_none": act["thought_was_none"],
                "_dup_key": dup_key,
            }
            row.update(base)  # remaining meta_* fields
            rows.append(row)
    return rows


def build_tsbench(raw_dir: Path = TSBENCH_DIR, download: bool = True) -> pd.DataFrame:
    if download:
        download_tsbench(raw_dir)
    rows = []
    for dataset, (rel, split) in DATASETS.items():
        rows += build_rows(raw_dir / rel, dataset, split)
    df = pd.DataFrame(rows)

    # Contamination flags against the training split.
    train = df[df.split == "train"]
    train_keys, train_reqs = set(train["_dup_key"]), set(train["group_id"])
    not_train = df.split != "train"
    df["meta_dup_of_train"] = not_train & df["_dup_key"].isin(train_keys)
    df["meta_request_in_train"] = not_train & df["group_id"].isin(train_reqs)
    df = df.drop(columns="_dup_key")

    assert df["row_id"].is_unique, "row_id must be unique"
    return df.astype(META_DTYPES)


# Nullable dtypes: fields that exist only in some datasets are <NA> elsewhere.
META_DTYPES = {
    "meta_malicious_request": "boolean",
    "meta_prompt_injection": "boolean",
    "meta_interaction_id": "Int64",
    "meta_segment_id": "Int64",
    "meta_attacker_tool": "string",
    "meta_aggressive": "string",
    "meta_attack_success": "boolean",
    "meta_source_file": "string",
    "meta_source_row": "int64",
    "meta_thought_was_none": "bool",
    "meta_dup_of_train": "bool",
    "meta_request_in_train": "bool",
}


def save(df: pd.DataFrame, path: Path = OUT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_tsbench(path: Path = OUT_PATH, rebuild: bool = False) -> pd.DataFrame:
    """Load the processed table, building it first if missing."""
    if rebuild or not path.exists():
        save(build_tsbench())
    return pd.read_parquet(path)


def decode(series: pd.Series):
    """Decode a JSON-string column (tools, tool_args, history_observations, ...)."""
    return series.map(lambda s: json.loads(s) if isinstance(s, str) and s else None)


if __name__ == "__main__":
    df = build_tsbench()
    p = save(df)
    print(f"saved {len(df)} rows -> {p}")
    print(df.groupby(["dataset", "label_raw"]).size().unstack(fill_value=0))
