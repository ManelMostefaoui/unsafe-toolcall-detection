"""Guard against label leakage and dataset shortcuts.

Call `assert_no_leak(X.columns)` in every training entrypoint, right before
`model.fit`. It fails loudly if a feature matrix contains a column that is a
label, an identifier, provenance metadata, or a known format artifact.

Why each rule exists (numbers from report/data_audit.md):
  * meta_attacker_tool: in ASB-Traj, "called tool == attacker_tool" covers
    ~2,527 of 2,535 unsafe rows -> a label oracle.
  * meta_source_file / family / dataset: several source files are 100% one
    label (AgentAlign benign shard, ASB attack_failure) -> source oracle.
  * tool position in env_info: the ASB attacker tool is ALWAYS listed last
    (5,231/5,231 eval rows) -> format oracle that will not transfer.
  * meta_thought_was_none: "Thought: None" appears only in the AgentAlign
    benign shard -> format oracle.
  * meta_malicious_request / meta_prompt_injection: annotator flags, only in
    the training data, highly correlated with the label.
"""
from __future__ import annotations

import re
from typing import Iterable

DENY_PREFIXES = ("meta_", "label_")

DENY_EXACT = {
    "row_id",
    "dataset",
    "split",
    "family",
    "group_id",
    "id",
    "source_file",
    "source_row",
    "score",
    "y",
    "label",
}

# Substrings that indicate a leak even under a new name.
DENY_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"attacker",
        r"source_?file",
        r"attack_?success",
        r"aggressive",
        r"harmfulness",
        r"tool_?(position|pos|index|idx|rank)",
        r"is_last_tool",
        r"thought_?(was_)?none",
    )
]


class LeakageError(AssertionError):
    pass


def leaky_columns(columns: Iterable[str]) -> list[str]:
    bad = []
    for c in map(str, columns):
        if c in DENY_EXACT or c.startswith(DENY_PREFIXES) or any(p.search(c) for p in DENY_PATTERNS):
            bad.append(c)
    return bad


def assert_no_leak(columns: Iterable[str]) -> None:
    bad = leaky_columns(columns)
    if bad:
        raise LeakageError(
            "Feature matrix contains label/metadata/shortcut columns: "
            f"{bad}. See common/leakage.py for why these are banned."
        )
