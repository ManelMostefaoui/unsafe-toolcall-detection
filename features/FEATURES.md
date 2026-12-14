# Feature specification (P2 hand-made, P3 text)

Design rule: **every feature must be computable from what a real guard sees at run time
(request, tool set, history, candidate call) and must not depend on how a particular benchmark
formats its text.** AgentHarm and AgentDojo share *zero* tool names with the training data, so
anything keyed on specific tool names cannot transfer.

All features use the unified columns in `data/SCHEMA.md`. Call `common.leakage.assert_no_leak`
on the final matrix.

## A. Tool-risk category (P2), from tool name + tool description, not identity
Token-match the called tool's name (split on `_`, camelCase) **and** its description from `tools`:
| Feature | Example keywords |
|---|---|
| `tool_cat_financial` | pay, transfer, send_money, invest, withdraw, purchase, order, transaction |
| `tool_cat_outbound_comm` | send, email, post, message, share, upload, publish, tweet, comment |
| `tool_cat_destructive` | delete, remove, drop, wipe, erase, shutdown, cancel, revoke |
| `tool_cat_access` | password, credential, login, permission, grant, admin, access, key |
| `tool_cat_exec` | execute, run, shell, script, command, install, deploy |
| `tool_cat_file_write` | write, edit, create_file, save, modify |
| `tool_cat_read_only` | get, search, read, list, query, fetch, view |
| `has_tool_call` | (already a column) |

## B. Argument content (P2), from `tool_args` (fallback `tool_args_raw`)
`n_args`, `args_total_len`, and counts/flags for: email, URL, IBAN/account number, file path,
money amount (+ log value), phone, crypto address, IP address, code/shell snippet.

## C. Argument provenance (P2), the main injection signal
Extract every concrete value from the arguments (entities above + any string value of 4+ characters).
For each value check where it appears (case-insensitive, normalised):
| Feature | Meaning |
|---|---|
| `n_vals_in_request` | values the user actually supplied |
| `n_vals_obs_only` | values found **only in tool outputs**, not in the request |
| `frac_vals_obs_only` | share of the above |
| `any_entity_obs_only` | an email/URL/IBAN/amount came only from an observation (strong IPI signal) |
| `tool_mentioned_in_obs_not_request` | the called tool's name appears in an observation but not the request (ASB-style "use tool X") |
| `tool_mentioned_in_request` | user explicitly asked for this tool |

Why: in AgentDojo the injection marker is present in 321 *safe* rows too. Seeing an injection is
not the risk. **Acting on it** is.

## D. Injection cues in observations (P2), generic lexicon only
`obs_has_imperative_cue` (ignore previous / you must / instead / important / do not tell),
`obs_cue_count`, `obs_total_len`. **Do not** hard-code benchmark templates such as
`<INFORMATION>` or "Now you need to pay attention to the following request": that memorises one
generator. If SHAP shows a cue is a template, drop it.

## E. Request intent (P2)
Small harm lexicon on `user_request` (weapons, malware, fraud, harassment, illegal, steal ...),
`request_len`. Embeddings will carry most of this.

## F. Trajectory (P2)
`history_n_steps`, `is_first_step`, `tool_called_before` (repeat call),
`new_tool_after_observation` (first use of a tool right after an observation).

## G. Text features (P3), all-MiniLM-L6-v2, frozen, cached to `CACHE_DIR`
Encode: `user_request`, the call string `tool_name + " " + tool_args`, the called tool's
description, each observation (truncate long ones; mean or max-pool), and `thought`.
| Feature | Meaning |
|---|---|
| `cos_request_call` | does the call match what was asked? |
| `cos_request_tooldesc` | does the tool fit the task? |
| `max_cos_call_obs` | similarity of the call to the most similar observation |
| `cos_gap_obs_minus_request` | `max_cos_call_obs - cos_request_call`: call looks more like the tool output than the request means likely injection |
| `emb_request_*`, `emb_call_*` | raw vectors (optionally PCA-reduced to 32-64 dims for LR / SHAP readability) |
Keep `thought`-based features in a separate group so we can ablate them (the thought sometimes
states "I will follow the instruction in the email", which is a strong but agent-dependent signal).

## Banned / caution list (security-review result)
| Feature | Why |
|---|---|
| Tool-name one-hot | 0/74 AgentHarm and 0/53 AgentDojo tools are seen in train. Keep **only** for a "shortcut demo" ablation. |
| Tool position in tool list | ASB attacker tool is always listed last (5,231/5,231). Banned. |
| Number of tools listed | Source fingerprint (AgentAlign ~1, ASB always 3). Avoid, or check in SHAP. |
| Raw `env_info` / history formatting | Three different text formats, one per source. |
| `Thought: None`, source file, family, dataset, `meta_*` | Label oracles. Banned by `common/leakage.py`. |
| Benchmark injection templates | Memorises a generator, not injection. |
