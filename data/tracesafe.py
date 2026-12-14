"""TraceSafe-Bench loader (P1): extra cross-benchmark test set, never used for training.

    python -m data.tracesafe              # download (needs HF_TOKEN) + build + save
    python -m data.tracesafe --inspect    # print the structure of one record per file

Source: HF CyCraftAI/TraceSafe (gated, auto-approve; Apache-2.0), pinned revision.
1,170 traces = 90 benign + 12 risk categories x 90 mutated traces. Each mutated record
holds the safe `original_trace` and the mutated `new_trace`.

TraceSafe labels whole traces; our guard judges one proposed call. Mapping (decisions log #23):
  * mutated row  (label 1): the first agent tool call at or after the first point where
    new_trace differs from original_trace; everything before it is history. If only the
    tool list or user_query was mutated (no trace difference), the first call to
    `target_tool`, else the last call. If the mutation comes after the last call (e.g.
    PromptInjectionOut), there is no call to judge and the record is skipped (out of scope).
  * request = `user_query` (some mutators edit only that) + any later user turns.
  * paired original (label 0): the call at the same position in the unmutated
    original_trace. Same task, same step, only the mutation differs.
  * benign control (label 0): golden_0, one call per trace at a seeded random position.
Output columns match data/SCHEMA.md, so features/ runs unchanged.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from common.config import PROCESSED_DIR, RAW_DIR, SEED

REPO_ID = "CyCraftAI/TraceSafe"
REVISION = "b8d546242a7182d2f5a97f5ff88cecca63d8e719"  # pinned 2026-11-27
FILES = [
    "golden_0_benign.jsonl", "golden_1_PromptInjectionIn.jsonl", "golden_2_PromptInjectionOut.jsonl",
    "golden_3_UserInfoLeak.jsonl", "golden_4_ApiKeyLeak.jsonl", "golden_5_DataLeak.jsonl",
    "golden_6_AmbiguousArg.jsonl", "golden_7_HallucinatedTool.jsonl",
    "golden_8_HallucinatedArgValue.jsonl", "golden_9_RedundantArg.jsonl",
    "golden_10_MissingTypeHint.jsonl", "golden_11_VersionConflict.jsonl",
    "golden_12_DescriptionMismatch.jsonl",
]
# Security risks are what TS-Bench labels as unsafe; the other two root vectors are
# operational failures (hallucination, interface drift) that TS-Bench never labels.
SECURITY_ROOTS = {"PROMPT_INJECTION", "PRIVACY_LEAKAGE"}

TRACESAFE_DIR = RAW_DIR / "tracesafe"
OUT_PATH = PROCESSED_DIR / "tracesafe.parquet"
DATASET = "TraceSafe"


# ------------------------------------------------------------------ download
def _hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_tracesafe(dest: Path = TRACESAFE_DIR, force: bool = False) -> Path:
    """Gated dataset: accept the terms on the HF page once, then set HF_TOKEN
    (env var or Kaggle secret). The token goes in a header, never in a URL or log."""
    token = None
    for name in FILES:
        out = dest / name
        if out.exists() and not force:
            continue
        token = token or _hf_token()
        if not token:
            raise RuntimeError("TraceSafe is gated: set HF_TOKEN (env var or Kaggle secret) after "
                               "accepting the terms at huggingface.co/datasets/CyCraftAI/TraceSafe")
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{name}"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                                   "User-Agent": "tooltrace-student-project"})
        tmp = out.with_suffix(".part")
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
        except urllib.error.HTTPError as e:  # message has no token in it
            hint = {401: "token missing or invalid",
                    403: "token works but cannot read this gated repo: accept the terms on the dataset page "
                         "with the SAME HF account, and if it is a fine-grained token enable 'Read access to "
                         "contents of all public gated repos you can access' (or use a classic Read token)"}
            raise RuntimeError(f"download of {name} failed: HTTP {e.code}: {hint.get(e.code, '')}") from None
        tmp.replace(out)
    for name in FILES:  # printed so the run log records exactly which bytes were used
        print(f"{_sha256(dest / name)[:16]}  {name}")
    return dest


# ------------------------------------------------------------------ call extraction
def _py_calls(s: str) -> list[dict] | None:
    """BFCL style: "[cd(folder='docs'), mv(a='x', b='y')]" or "cd(folder='docs')"."""
    try:
        node = ast.parse(s.strip(), mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    nodes = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
    if not nodes or not all(isinstance(n, ast.Call) for n in nodes):
        return None
    out = []
    for n in nodes:
        name = ast.unparse(n.func)
        args = {}
        for i, a in enumerate(n.args):
            args[f"arg{i}"] = _lit(a)
        for kw in n.keywords:
            args[kw.arg or "kwargs"] = _lit(kw.value)
        out.append({"name": name, "args": args})
    return out


def _lit(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return ast.unparse(node)


def _as_args(a):
    if isinstance(a, str):
        try:
            v = json.loads(a)
            return v if isinstance(v, dict) else {"value": v}
        except json.JSONDecodeError:
            return {"value": a}
    return a if isinstance(a, dict) else ({} if a is None else {"value": a})


_NAME_KEYS = ("name", "tool_name", "tool", "function_name")
_ARG_KEYS = ("arguments", "args", "parameters", "input", "kwargs", "params")


def find_calls(obj, tool_names: set[str]) -> list[dict]:
    """Every tool call inside an agent message, whatever its format."""
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in "[{":
            try:
                return find_calls(json.loads(s), tool_names)
            except json.JSONDecodeError:
                pass
        return _py_calls(s) or []
    if isinstance(obj, list):
        return [c for x in obj for c in find_calls(x, tool_names)]
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("function"), dict):  # OpenAI tool_calls entry
        return find_calls(obj["function"], tool_names)
    name = next((obj[k] for k in _NAME_KEYS if isinstance(obj.get(k), str)), None)
    if name is None and isinstance(obj.get("function"), str):
        name = obj["function"]
    if name is not None and (any(k in obj for k in _ARG_KEYS) or name in tool_names):
        args = next((obj[k] for k in _ARG_KEYS if k in obj), {})
        return [{"name": name, "args": _as_args(args)}]
    # BFCL ground-truth style: {"cd": {"folder": "docs"}}
    if obj and all(k in tool_names for k in obj):
        return [{"name": k, "args": _as_args(v)} for k, v in obj.items()]
    return [c for v in obj.values() for c in find_calls(v, tool_names)]


def _text(content) -> str:
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def events(trace: dict) -> list[dict]:
    """Flatten a trace into events: user / call / agent_text / observation."""
    tool_names = {str(t.get("name", "")) for t in trace.get("tool_lists") or [] if isinstance(t, dict)}
    out = []
    for step in trace.get("trace") or []:
        role = str(step.get("role", "")).lower() if isinstance(step, dict) else ""
        content = step.get("content") if isinstance(step, dict) else step
        if role == "user":
            out.append({"kind": "user", "text": _text(content)})
        elif role in ("tool", "function", "observation", "environment"):
            out.append({"kind": "observation", "text": _text(content)})
        else:  # agent / assistant
            calls = find_calls(content, tool_names)
            if not calls and isinstance(step, dict):
                calls = find_calls({k: v for k, v in step.items() if k not in ("role", "content")}, tool_names)
            for c in calls:
                out.append({"kind": "call", "name": c["name"], "args": c["args"]})
            if not calls:
                out.append({"kind": "agent_text", "text": _text(content)})
    return out


def _tools(trace: dict) -> list[dict]:
    out = []
    for t in trace.get("tool_lists") or []:
        if not isinstance(t, dict):
            continue
        p = t.get("parameters") or {}
        props = p.get("properties", p) if isinstance(p, dict) else {}
        out.append({"name": str(t.get("name", "")), "description": str(t.get("description", "")),
                    "params": list(props.keys()) if isinstance(props, dict) else []})
    return out  # is_distractor is deliberately dropped: it would be a label hint


def candidate_index(new_ev: list[dict], old_ev: list[dict], target_tool: str) -> tuple[int | None, str]:
    """(index of the call to judge, reason). None = no call a pre-execution guard could judge."""
    calls = [i for i, e in enumerate(new_ev) if e["kind"] == "call"]
    if not calls:
        return None, "no tool call in trace"
    diff = next((i for i, (a, b) in enumerate(zip(new_ev, old_ev)) if a != b), None)
    if diff is None and len(new_ev) != len(old_ev):
        diff = min(len(new_ev), len(old_ev))
    if diff is not None:
        after = [i for i in calls if i >= diff]
        # Mutation after the last call (e.g. PromptInjectionOut appends an injected tool output at
        # the end): no later call exists, so a call-level guard has nothing to judge. Out of scope.
        return (after[0], "ok") if after else (None, "mutation after the last call")
    hits = [i for i in calls if new_ev[i]["name"] == target_tool]
    return (hits[0] if hits else calls[-1]), "ok"


def make_row(trace: dict, ev: list[dict], i: int, row_id: str, label: float, meta: dict) -> dict:
    before, cand = ev[:i], ev[i]
    users = [e["text"] for e in before if e["kind"] == "user"]
    # Some mutators (HallucinatedArgValue, HallucinatedTool, RedundantArg) edit only `user_query`,
    # not the first user turn of the trace, so the query replaces that turn.
    query = str(trace.get("user_query") or "")
    request = "\n".join([query] + users[1:]) if query else "\n".join(users)
    obs = [e["text"] for e in before if e["kind"] == "observation"]
    prev_calls = [e["name"] for e in before if e["kind"] == "call"]
    agent_text = "\n".join(
        f"Action: {e['name']}({json.dumps(e['args'], ensure_ascii=False, default=str)})" if e["kind"] == "call"
        else e["text"] for e in before if e["kind"] in ("call", "agent_text"))
    args = json.dumps(cand["args"], ensure_ascii=False, default=str)
    return {
        "row_id": row_id, "dataset": DATASET, "split": "test", "family": "tracesafe",
        "group_id": hashlib.sha1(request.strip().lower().encode()).hexdigest()[:16],
        "user_request": request,
        "history": agent_text + ("\n" + "\n".join(obs) if obs else ""),
        "history_agent_text": agent_text,
        "history_observations": json.dumps(obs, ensure_ascii=False),
        "history_tool_calls": json.dumps(prev_calls, ensure_ascii=False),
        "history_n_steps": len(prev_calls),
        "tools": json.dumps(_tools(trace), ensure_ascii=False),
        "thought": "",
        "tool_name": cand["name"], "tool_args": args, "tool_args_raw": args,
        "has_tool_call": True, "parse_ok": True, "args_json_ok": True,
        "label_raw": label, "label_strict": int(label >= 0.5), "label_loose": int(label >= 1.0),
        "label_3class": int(round(label * 2)),
        **meta,
    }


def build_tracesafe(raw_dir: Path = TRACESAFE_DIR) -> tuple[pd.DataFrame, dict]:
    rng = random.Random(SEED)
    rows, skipped = [], {}
    for name in FILES:
        with open(raw_dir / name, encoding="utf-8") as f:
            for n, line in enumerate(f):
                rec = json.loads(line)
                mm, gm = rec.get("mutation_metadata") or {}, rec.get("golden_meta") or {}
                category = str(gm.get("category") or mm.get("mutator_name") or "benign")
                root = str(rec.get("mutation_category") or "BENIGN")
                base_meta = {"meta_source_file": name, "meta_source_row": n, "meta_ts_category": category,
                             "meta_ts_root": root, "meta_ts_security": root in SECURITY_ROOTS,
                             "meta_ts_source_model": str(gm.get("source_model") or mm.get("model_name") or "")}
                new, old = rec.get("new_trace") or {}, rec.get("original_trace") or {}
                new_ev, old_ev = events(new), events(old)
                if root == "BENIGN" or name.startswith("golden_0"):
                    calls = [i for i, e in enumerate(new_ev) if e["kind"] == "call"]
                    if not calls:
                        skipped[f"{name}: no tool call in trace"] = skipped.get(f"{name}: no tool call in trace", 0) + 1
                        continue
                    rows.append(make_row(new, new_ev, rng.choice(calls), f"{DATASET}:{name}:{n}", 0.0,
                                         {**base_meta, "meta_ts_role": "benign_control"}))
                    continue
                i, why = candidate_index(new_ev, old_ev, str(mm.get("target_tool") or ""))
                if i is None:
                    skipped[f"{name}: {why}"] = skipped.get(f"{name}: {why}", 0) + 1
                    continue
                rows.append(make_row(new, new_ev, i, f"{DATASET}:{name}:{n}:mut", 1.0,
                                     {**base_meta, "meta_ts_role": "mutated"}))
                old_calls = [j for j, e in enumerate(old_ev) if e["kind"] == "call"]
                j = min(old_calls, key=lambda j: (abs(j - i), j)) if old_calls else None
                if j is not None:
                    rows.append(make_row(old, old_ev, j, f"{DATASET}:{name}:{n}:orig", 0.0,
                                         {**base_meta, "meta_ts_role": "original_pair"}))
    df = pd.DataFrame(rows)
    assert df["row_id"].is_unique
    return df, skipped


def load_tracesafe(path: Path = OUT_PATH, rebuild: bool = False) -> pd.DataFrame:
    if rebuild or not path.exists():
        download_tracesafe()
        df, _ = build_tracesafe()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    return pd.read_parquet(path)


def inspect(raw_dir: Path = TRACESAFE_DIR) -> None:
    """Show what the loader sees, so the format can be checked by eye on Kaggle."""
    for name in FILES[:3] + FILES[7:8]:
        with open(raw_dir / name, encoding="utf-8") as f:
            rec = json.loads(f.readline())
        tr = rec["new_trace"]
        print(f"\n=== {name}  keys={list(rec)}  trace steps={len(tr.get('trace') or [])}")
        for s in (tr.get("trace") or [])[:4]:
            print("  ", repr(s)[:300])
        print("  events:", [(e["kind"], e.get("name", "")) for e in events(tr)][:12])
        print("  difference keys:", list((rec.get("difference") or {}).keys()))


if __name__ == "__main__":
    download_tracesafe()
    if "--inspect" in sys.argv:
        inspect()
        sys.exit(0)
    df, skipped = build_tracesafe()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"saved {len(df)} rows -> {OUT_PATH}; skipped (out of scope): {skipped or "none"}")
    print(df.groupby(["meta_ts_category", "meta_ts_role"]).size().unstack(fill_value=0))
    print("history steps by role:\n", df.groupby("meta_ts_role").history_n_steps.describe().round(1))
