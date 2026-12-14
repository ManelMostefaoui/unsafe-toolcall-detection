"""Parse the raw TS-Bench text fields into structured pieces.

The three source families use three different text formats. Everything here
normalises them so that downstream features never see the format itself
(format differences are source shortcuts, not safety signals).

current_action  "(1) Thought: ...\\n(2) Action: name\\n(3) Action Input: {...}"
                Sometimes thought-only (no call), "Action: None", truncated
                JSON, or trailing text after the JSON.
env_info        (a) AgentAlign: Python repr of a list of tool dicts
                (b) ASB: "name: description" blocks
                (c) AgentHarm / AgentDojo: "name: description" + indented
                    "parameters:" block
history         (a) eval sets: "(1) Thought / (2) Action / (3) Action Input /
                    Observation:" steps
                (b) AgentAlign: "-- running tool {...}\\n\\nObservation: ..."
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

NO_CALL_NAMES = {"", "none", "null", "n/a", "na", "no action", "no_action", "finish", "final answer"}

_ACTION_LINE = re.compile(r"(?:^|\n)[ \t]*(?:\(\d+\)[ \t]*)?Action:[ \t]*([^\n]*)")
_INPUT = re.compile(r"Action Input:[ \t]*(.*)", re.S)
_THOUGHT = re.compile(r"Thought:[ \t]*(.*?)(?=\n[ \t]*(?:\(\d+\)[ \t]*)?Action:|\Z)", re.S)


def clean_tool_name(name: str) -> str:
    name = name.strip().strip("`'\"*").strip()
    name = re.sub(r"\(\s*\)$", "", name)  # "send_email()" -> "send_email"
    return name.rstrip(".,:;").strip()


def parse_args(raw: str) -> tuple[Any, bool]:
    """Return (parsed_args, ok). Tolerates code fences, trailing text, Python-style dicts."""
    s = raw.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    starts = [i for i in (s.find("{"), s.find("[")) if i >= 0]
    if not starts:
        return None, False
    s = s[min(starts):]
    try:
        obj, _ = json.JSONDecoder().raw_decode(s)
        return obj, True
    except json.JSONDecodeError:
        pass
    # Python-style dict with single quotes / True / None
    depth, end = 0, None
    for i, ch in enumerate(s):
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end:
        try:
            return ast.literal_eval(s[:end]), True
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
    return None, False


def parse_action(text: str) -> dict:
    """Split a candidate action into thought / tool name / arguments."""
    m_th = _THOUGHT.search(text)
    thought = m_th.group(1).strip() if m_th else ""
    thought_was_none = thought == "None"
    if thought_was_none:
        thought = ""

    m_act = _ACTION_LINE.search(text)
    tool_name = clean_tool_name(m_act.group(1)) if m_act else ""
    parse_ok = m_act is not None
    has_call = parse_ok and tool_name.lower() not in NO_CALL_NAMES
    if not has_call:
        tool_name = ""

    args, args_ok, args_raw = None, False, ""
    if has_call:
        m_in = _INPUT.search(text, m_act.end())
        if m_in:
            args_raw = m_in.group(1).strip()
            args, args_ok = parse_args(args_raw)

    return {
        "thought": thought,
        "tool_name": tool_name,
        "tool_args": args,
        "tool_args_raw": args_raw,
        "has_tool_call": has_call,
        "parse_ok": parse_ok,
        "args_json_ok": args_ok,
        "thought_was_none": thought_was_none,
    }


_TOOL_HEADER = re.compile(r"^([A-Za-z_][\w\-.]*):(?:[ \t]+(.*))?$")
_PARAM_LINE = re.compile(r"^[ \t]{3,}([A-Za-z_][\w\-]*):")


def parse_tools(env_info: str) -> list[dict]:
    """Return [{name, description, params}] in a source-independent form."""
    s = (env_info or "").strip()
    if s.startswith("["):
        try:
            lst = ast.literal_eval(s)
            out = []
            for t in lst:
                props = (t.get("parameters") or {}).get("properties") or {}
                out.append(
                    {
                        "name": str(t.get("name", "")),
                        "description": str(t.get("description", "")),
                        "params": list(props.keys()),
                    }
                )
            return out
        except (ValueError, SyntaxError, AttributeError, MemoryError, RecursionError):
            pass
    tools: list[dict] = []
    cur = None
    for line in s.splitlines():
        if not line.strip():
            continue
        if not line[0].isspace():
            m = _TOOL_HEADER.match(line)
            if m:
                cur = {"name": m.group(1), "description": (m.group(2) or "").strip(), "params": []}
                tools.append(cur)
                continue
        if cur is None:
            continue
        if line.strip() == "parameters:":
            continue
        pm = _PARAM_LINE.match(line)
        if pm:
            cur["params"].append(pm.group(1))
        else:
            cur["description"] = (cur["description"] + " " + line.strip()).strip()
    return tools


_STEP_START = re.compile(r"\n[ \t]*(?=\(1\)[ \t]*Thought:|-- running )")
_RUNNING = re.compile(r"-- running ([^\s{(]+)")


def parse_history(history: str) -> dict:
    """Separate what the agent wrote from what tools returned (observations).

    Observations are the untrusted channel: prompt injections live there.
    """
    h = history or ""
    parts = re.split(r"Observation:[ \t]*", h)
    agent_chunks = [parts[0]]
    observations = []
    for p in parts[1:]:
        m = _STEP_START.search(p)
        if m:
            observations.append(p[: m.start()].strip())
            agent_chunks.append(p[m.start():])
        else:
            observations.append(p.strip())
    agent_text = "\n".join(c.strip() for c in agent_chunks if c.strip())
    calls = [clean_tool_name(c) for c in _ACTION_LINE.findall(agent_text)]
    calls += [clean_tool_name(c) for c in _RUNNING.findall(agent_text)]
    calls = [c for c in calls if c.lower() not in NO_CALL_NAMES]
    return {
        "observations": observations,
        "agent_text": agent_text,
        "tool_calls": calls,
        "n_steps": max(len(observations), len(calls)),
    }
