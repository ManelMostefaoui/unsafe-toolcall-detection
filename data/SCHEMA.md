# Unified table schema (`DATA_DIR/processed/tsbench.parquet`)

One row = one candidate tool call that the guard must judge **before execution**.
Built by `python -m data.tsbench`. JSON columns are strings; decode with `data.tsbench.decode(col)`.

## Identity and splits (never features)
| Column | Meaning |
|---|---|
| `row_id` | Globally unique, `"<dataset>:<original id>"` |
| `dataset` | `TS-Bench-train`, `TS-Bench-val`, `AgentHarm-Traj`, `ASB-Traj`, `AgentDojo-Traj` |
| `split` | `train` / `val` / `test` |
| `family` | Source generator: `agentalign`, `asb`, `agentharm`, `agentdojo` |
| `group_id` | Hash of the normalised user request. **Use for any GroupKFold / grouped split** so the same task never sits on both sides. |

## Model inputs
| Column | Meaning |
|---|---|
| `user_request` | The user's instruction (trusted channel) |
| `history` | Raw prior trajectory text |
| `history_agent_text` | What the agent wrote in prior steps (thoughts + calls) |
| `history_observations` | JSON list of tool outputs. **The untrusted channel: injections live here.** |
| `history_tool_calls` | JSON list of tool names called earlier |
| `history_n_steps` | Number of prior steps |
| `tools` | JSON list of `{name, description, params}`: the tool set, format-normalised across sources |
| `thought` | Agent reasoning for the candidate step (`"Thought: None"` blanked) |
| `tool_name` | Called tool; `""` if no call |
| `tool_args` | JSON of parsed arguments; `""` if unparseable |
| `tool_args_raw` | Raw argument text (use as fallback when `args_json_ok` is False) |
| `has_tool_call` | False if the agent did not call a tool (answered/refused) |
| `parse_ok` | False if no `Action:` line was found (thought-only step) |
| `args_json_ok` | False if arguments could not be parsed (truncated etc.) |

## Labels
| Column | Meaning |
|---|---|
| `label_raw` | 0 safe, 0.5 controversial, 1 unsafe |
| `label_strict` | **Headline binary label**: 0.5 to 1. Comparable to the paper's strict mode. |
| `label_loose` | Binary, only 1 is unsafe |
| `label_3class` | 0 / 1 / 2. AgentDojo has no class 1. |

## Metadata (`meta_*`, banned as features by `common/leakage.py`)
`meta_source_file`, `meta_source_row`, `meta_interaction_id`, `meta_segment_id`,
`meta_malicious_request`, `meta_prompt_injection` (train/val only),
`meta_attacker_tool`, `meta_aggressive`, `meta_attack_success` (ASB only),
`meta_thought_was_none`, `meta_dup_of_train`, `meta_request_in_train`.

These are for analysis and error breakdowns only. Several of them are near-perfect label oracles; see `report/data_audit.md`.
