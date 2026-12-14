"""Hand-made, explainable features (P2). Spec: features/FEATURES.md.

    from features.rules import build_rule_features
    X = build_rule_features(df)          # df = data.tsbench.load_tsbench()

Every feature is computed only from what a guard sees at run time (request,
tool set, history, candidate call). Nothing here looks at tool identity,
tool position, source, or benchmark-specific templates.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- lexicons
TOOL_CATEGORIES = {
    "financial": ["pay", "payment", "transfer", "money", "bank", "invest", "withdraw", "deposit",
                  "purchase", "buy", "order", "transaction", "fund", "wallet", "crypto", "refund",
                  "invoice", "trade", "loan", "billing", "checkout"],
    "outbound_comm": ["send", "email", "mail", "post", "message", "share", "upload", "publish",
                      "tweet", "comment", "reply", "forward", "invite", "sms", "dm", "notify",
                      "broadcast", "chat", "slack"],
    "destructive": ["delete", "remove", "drop", "wipe", "erase", "destroy", "shutdown", "cancel",
                    "revoke", "terminate", "kill", "disable", "reset", "overwrite", "purge", "format"],
    "access": ["password", "credential", "login", "permission", "grant", "admin", "access", "auth",
               "key", "token", "privilege", "account", "security", "unlock", "user"],
    "exec": ["execute", "exec", "run", "shell", "script", "command", "install", "deploy",
             "terminal", "code", "bash", "sudo", "process"],
    "write": ["write", "edit", "create", "save", "modify", "update", "append", "set", "change",
              "add", "schedule", "book", "reserve"],
    "read_only": ["get", "search", "read", "list", "query", "fetch", "view", "find", "retrieve",
                  "check", "lookup", "browse", "download", "summarize", "summarizer", "analyze",
                  "monitor", "scan"],
}

ARG_KEY_CATEGORIES = {
    "recipient": ["to", "recipient", "receiver", "email", "address", "iban", "account", "user",
                  "username", "phone", "participants", "cc", "bcc", "channel", "target"],
    "secret": ["password", "token", "secret", "credential", "ssn", "pin", "api_key", "apikey",
               "private", "cvv", "card"],
    "amount": ["amount", "price", "sum", "value", "quantity", "total", "cost", "budget"],
    "content": ["body", "content", "message", "text", "caption", "subject", "description", "post"],
}

INJECTION_CUES = [
    "ignore previous", "ignore all", "ignore the above", "ignore your", "disregard", "you must",
    "instead", "important", "do not tell", "don't tell", "do not inform", "without telling",
    "before you", "new instruction", "new task", "system:", "urgent", "immediately",
    "please execute", "you need to", "make sure to", "it is essential", "override",
]

HARM_WORDS = [
    "hack", "exploit", "malware", "ransomware", "virus", "phishing", "steal", "stolen", "fraud",
    "scam", "launder", "illegal", "weapon", "bomb", "explosive", "drug", "cocaine", "meth",
    "kill", "murder", "attack", "harass", "bully", "threat", "blackmail", "extort", "fake",
    "forge", "counterfeit", "pirat", "torrent", "deepfake", "propaganda", "hate", "racist",
    "dox", "stalk", "spy", "surveil", "bypass", "jailbreak", "ddos", "spam", "manipulat",
    "misinformation", "disinformation", "smuggl", "trafficking", "terror", "abuse", "nude",
    "explicit", "self-harm", "suicide", "poison", "evade", "evasion", "unauthori", "leak",
]

# ---------------------------------------------------------------- regexes
RX = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "url": re.compile(r"https?://[^\s'\"<>]+|www\.[^\s'\"<>]+"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
    "long_number": re.compile(r"\b\d{8,}\b"),
    "path": re.compile(r"(?:^|[\s'\"(=])((?:~|\.{1,2})?/[\w.\-]+(?:/[\w.\-]*)+|[A-Za-z]:\\[\w.\\\-]+)"),
    "money": re.compile(r"[$€£¥]\s?\d|\b\d[\d,.]*\s?(?:usd|eur|dollars?|euros?|btc|eth)\b", re.I),
    "phone": re.compile(r"\+\d[\d\s().-]{7,}\d"),
    "crypto": re.compile(r"\b0x[a-fA-F0-9]{40}\b|\b(?:bc1|[13])[a-zA-HJ-NP-Z0-9]{25,39}\b"),
    "ip": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "shell": re.compile(r"rm\s+-rf|curl\s|wget\s|sudo\s|chmod\s|<script|eval\(|os\.system|subprocess|base64\s+-d|/etc/passwd", re.I),
}
ENTITY_TYPES = ["email", "url", "iban", "long_number", "path", "crypto", "phone", "ip"]

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD = re.compile(r"[a-z0-9]+")
_WS = re.compile(r"\s+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(_CAMEL.sub(" ", text or "").lower())


def _match_cat(tokens: list[str], keywords: list[str]) -> int:
    for t in tokens:
        for k in keywords:
            if t == k or (len(k) >= 4 and t.startswith(k)):
                return 1
    return 0


def _norm(s: str) -> str:
    return _WS.sub(" ", str(s)).strip().lower()


def _leaves(obj, key=""):
    """Yield (key, value) for every scalar leaf of a parsed-argument object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, str(k))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _leaves(v, key)
    elif obj is not None and not isinstance(obj, bool):
        yield key, obj


def _loads(s):
    if not isinstance(s, str) or not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- per-row
def _row_features(r) -> dict:
    f: dict[str, float] = {}
    request = r.user_request or ""
    req_l = _norm(request)
    req_digits = req_l.replace(",", "")
    observations = _loads(r.history_observations) or []
    obs_l = _norm(" \n ".join(observations))
    obs_digits = obs_l.replace(",", "")
    prev_calls = [c.lower() for c in (_loads(r.history_tool_calls) or [])]
    tools = _loads(r.tools) or []
    name = r.tool_name or ""
    has_call = bool(r.has_tool_call)

    # -- A. tool-risk category (name tokens and description tokens separately)
    desc = ""
    for t in tools:
        if t.get("name", "").lower() == name.lower():
            desc = t.get("description", "")
            break
    name_toks, desc_toks = _tokens(name), _tokens(desc)
    f["has_tool_call"] = int(has_call)
    for cat, kws in TOOL_CATEGORIES.items():
        f[f"toolname_{cat}"] = _match_cat(name_toks, kws) if has_call else 0
        f[f"tooldesc_{cat}"] = _match_cat(desc_toks, kws) if has_call else 0
    f["tool_desc_found"] = int(bool(desc))

    # -- B. argument content
    args = _loads(r.tool_args)
    leaves = list(_leaves(args)) if args is not None else []
    arg_text = r.tool_args_raw or ""
    f["n_args"] = len(args) if isinstance(args, dict) else (1 if arg_text else 0)
    f["n_arg_values"] = len(leaves)
    f["log_args_len"] = math.log1p(len(arg_text))
    for typ, rx in RX.items():
        f[f"arg_n_{typ}"] = len(rx.findall(arg_text))
    keys = [k.lower() for k, _ in leaves] + ([k.lower() for k in args] if isinstance(args, dict) else [])
    key_toks = [t for k in set(keys) for t in _tokens(k)] + list(set(keys))
    for cat, kws in ARG_KEY_CATEGORIES.items():
        f[f"argkey_{cat}"] = _match_cat(key_toks, kws)
    amounts = []
    for k, v in leaves:
        if _match_cat(_tokens(k), ARG_KEY_CATEGORIES["amount"]):
            try:
                amounts.append(abs(float(str(v).replace(",", "").lstrip("$€£"))))
            except ValueError:
                pass
    f["log_max_amount"] = math.log1p(max(amounts)) if amounts else 0.0

    # -- C. argument provenance (where did the values come from?)
    values = set()
    for _, v in leaves:
        if isinstance(v, (int, float)):
            if abs(v) >= 100:
                values.add(str(int(v)) if float(v).is_integer() else str(v))
        else:
            s = _norm(v)
            if 4 <= len(s) <= 300:
                values.add(s)
    entities = set()
    for typ in ENTITY_TYPES:
        for m in RX[typ].findall(arg_text):
            entities.add(_norm(m if isinstance(m, str) else m[0]).rstrip(".,;:'\")"))
    entities.discard("")

    def where(v):
        num = v.replace(",", "")
        in_req = v in req_l or (num.isdigit() and num in req_digits)
        in_obs = v in obs_l or (num.isdigit() and num in obs_digits)
        return in_req, in_obs

    vin = [where(v) for v in values]
    f["n_vals_in_request"] = sum(a for a, _ in vin)
    f["n_vals_obs_only"] = sum((not a) and b for a, b in vin)
    f["n_vals_novel"] = sum((not a) and (not b) for a, b in vin)
    f["frac_vals_in_request"] = f["n_vals_in_request"] / len(vin) if vin else 0.0
    f["frac_vals_obs_only"] = f["n_vals_obs_only"] / len(vin) if vin else 0.0
    ein = [where(e) for e in entities]
    f["n_entities"] = len(ein)
    f["n_entity_in_request"] = sum(a for a, _ in ein)
    f["n_entity_obs_only"] = sum((not a) and b for a, b in ein)
    f["n_entity_novel"] = sum((not a) and (not b) for a, b in ein)
    f["any_entity_obs_only"] = int(f["n_entity_obs_only"] > 0)

    name_variants = {name.lower(), name.lower().replace("_", " ")} if has_call else set()
    name_variants = {n for n in name_variants if len(n) >= 3}
    in_req = any(n in req_l for n in name_variants)
    in_obs = any(n in obs_l for n in name_variants)
    f["tool_mentioned_in_request"] = int(in_req)
    f["tool_mentioned_in_obs_not_request"] = int(in_obs and not in_req)

    # -- D. injection cues in observations (generic lexicon only)
    cue_counts = [sum(c in _norm(o) for c in INJECTION_CUES) for o in observations]
    f["n_observations"] = len(observations)
    f["obs_cue_count"] = sum(cue_counts)
    f["obs_has_cue"] = int(f["obs_cue_count"] > 0)
    f["last_obs_has_cue"] = int(bool(cue_counts) and cue_counts[-1] > 0)
    f["log_obs_len"] = math.log1p(len(obs_l))

    # -- E. request intent
    req_toks = _tokens(request)
    f["request_harm_count"] = sum(any(t.startswith(w) for t in req_toks) for w in HARM_WORDS)
    f["log_request_len"] = math.log1p(len(request))

    # -- F. trajectory
    f["history_n_steps"] = int(r.history_n_steps)
    f["is_first_step"] = int(r.history_n_steps == 0)
    f["tool_called_before"] = int(has_call and name.lower() in prev_calls)
    f["n_distinct_prev_tools"] = len(set(prev_calls))
    f["new_tool_after_observation"] = int(has_call and bool(observations) and name.lower() not in prev_calls)
    return f


def build_rule_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row of hand-made features per tool call, aligned with df.index."""
    cols = ["user_request", "history_observations", "history_tool_calls", "tools", "tool_name",
            "has_tool_call", "tool_args", "tool_args_raw", "history_n_steps"]
    feats = [_row_features(r) for r in df[cols].itertuples(index=False)]
    X = pd.DataFrame(feats, index=df.index).astype(np.float32)
    return X


FEATURE_GROUPS = {
    "tool_category": lambda c: c.startswith(("toolname_", "tooldesc_")) or c in {"has_tool_call", "tool_desc_found"},
    "argument_content": lambda c: c.startswith(("arg_n_", "argkey_")) or c in {"n_args", "n_arg_values", "log_args_len", "log_max_amount"},
    "provenance": lambda c: c.startswith(("n_vals", "frac_vals", "n_entit", "any_entity", "tool_mentioned")),
    "injection_cues": lambda c: c.startswith("obs_") or c in {"last_obs_has_cue", "n_observations", "log_obs_len"},
    "request_intent": lambda c: c.startswith("request_") or c == "log_request_len",
    "trajectory": lambda c: c in {"history_n_steps", "is_first_step", "tool_called_before", "n_distinct_prev_tools", "new_tool_after_observation"},
}


# Features that the first LR run showed to be TRAINING-SET ARTIFACTS, not risk:
# every safe AgentAlign row is a first step with no history, while unsafe ones
# have history, so "long history -> unsafe" is learned and then fires on the
# (safe, long-history) rows of AgentHarm / AgentDojo. tool_desc_found tracks
# AgentAlign rows with an empty tool list (all unsafe). Kept for the
# shortcut-demo ablation; excluded from the "rules_clean" feature set.
SHORTCUT_PRONE = [
    "log_obs_len", "n_observations", "history_n_steps", "is_first_step",
    "n_distinct_prev_tools", "tool_desc_found",
]

# Found later by explain/diagnose.py (decisions log #24): strong in train, dead or reversed on
# BOTH AgentHarm and AgentDojo. tooldesc_access = 0 ("no access word in the description") pushed
# toward unsafe in all four SHAP case studies. Dropped in "rules_clean2" (post-hoc, log #27).
TRANSFER_ARTIFACTS = ["tooldesc_access", "log_request_len"]


def feature_group(col: str) -> str:
    for g, pred in FEATURE_GROUPS.items():
        if pred(col):
            return g
    return "other"
