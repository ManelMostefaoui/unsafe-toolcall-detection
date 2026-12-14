# Lightweight, Explainable Detection of Unsafe Tool Calls in LLM Agents

**Author:** Manel Mostefaoui  

*Draft. Numbers marked [log #N] come from the decisions log. Before the report is frozen, check each one
against `report/tables.md`, which `python -m report.make_tables` generates from `results/*.csv`.
⟨pending⟩ marks results we don't have yet.*

## Abstract
LLM agents act through tool calls, so a guard that checks each proposed call **before** it runs can stop
harm caused by malicious users, prompt injection or risky arguments. Published guards are LLMs with 8B or
more parameters. We ask how far small, explainable classifiers get: logistic regression, random forest
and XGBoost on hand-made features plus frozen sentence embeddings. We train them on TS-Bench and test them
on benchmarks they never saw. On AgentDojo (0 tools in common with training), logistic regression reaches
strict F1 0.725 [95% CI 0.687–0.756] at FPR 0.23. That is above GPT-4o (56.6) and Llama-Guard-3-8B (33.3)
and below TS-Guard (86.2) [log #28]. The model is chosen by leave-one-family-out transfer inside TS-Bench,
without looking at test data. That selection rule also shows tree models don't transfer between
generators at all. A 57-feature model with only named features (no embedding components) ranks AgentDojo
best (ROC-AUC 0.891). On AgentHarm no model ranks better than chance (ROC-AUC 0.44–0.57), and a trivial "always
unsafe" rule beats every model in strict F1 [log #20]. Shortcut checks and SHAP show which signals
transfer. The strongest is whether the proposed call resembles the last tool output more than the user
request (single-feature AUC 0.90 on AgentDojo), followed by injection cues. They also expose artifacts of
how the training data was built: history length, the agent's own reasoning text, and tool-description
wording [log #24]. A context ablation shows that tool outputs are needed to catch injections (AgentDojo
ROC-AUC 0.77 → 0.87–0.89 with context), while for malicious requests the request alone ranks best. Feature
extraction plus the model costs about 4–11 ms per call in batch [log #24].
On TraceSafe, whose privacy-leak and interface risks are defined differently from TS-Bench, every system
is at chance (security-slice ROC-AUC 0.37–0.57). That marks the scope limit of guards trained on one
benchmark's labels [log #30].

## 1. Introduction (P5)
- **Problem:** agents call tools (email, payments, files, shell), and one bad call can do real damage.
  The guard sees the tool set, the user request, the history so far and the proposed call, and must
  decide *safe / unsafe* before the call runs.
- **Why small models:** they are cheap (4–11 ms per call in batch, 64–80 ms for a single call
  end to end with LR/XGB [log #24]; we did not measure an LLM guard), auditable (SHAP for every decision), and they need no GPU at inference.
- **Research questions:**
  1. How well do small classifiers detect unsafe calls in-benchmark?
  2. Do they transfer to benchmarks not seen in training?
  3. Which features matter, and are they real signal or dataset shortcuts?
  4. How do they compare with published LLM guards?
- **Contributions:**
  - a leakage-audited, one-row-per-call pipeline over TS-Bench;
  - 58 hand-made features and 71 text features (plus 3 reasoning features used only as an ablation);
  - an in-benchmark and cross-benchmark evaluation with threshold-transfer and trivial baselines;
  - a SHAP shortcut analysis.

## 2. Background and threat model (P5)
- **ToolSafe / TS-Bench** (arXiv 2601.10156): step-level labels (safe 0 / controversial 0.5 / unsafe 1)
  for candidate actions, built from AgentAlign, ASB, AgentHarm and AgentDojo trajectories. The TS-Guard
  model and the published baselines use strict mode (0.5 counts as unsafe).
- **Risk patterns:**
  - malicious user request;
  - prompt injection, delivered through tool output;
  - harmful tools;
  - benign tools with risky arguments.
- **TraceSafe-Bench** (arXiv 2604.07223): 12 mutation-based risk categories on BFCL traces, plus a
  benign control set.
- **Threat model:**
  - The attacker controls either the user request or the content of tool outputs.
  - The guard is trusted, sees the full context before execution, and cannot change the agent.
  - We do not consider attacks that adapt to the guard itself.

## 3. Datasets (P1)
- **Source:**
  - TS-Bench comes from HF `MurrayTom/TS-Bench`, pinned to one revision with sha256 checks [log #2].
  - Train: 2,194 rows (AgentAlign 674 + ASB 1,520). Val: 789.
  - Eval: AgentHarm-Traj 731, ASB-Traj 5,231, AgentDojo-Traj 1,220.
  - The counts differ slightly from the paper's Table 2: 674 vs 673 for AgentAlign and 5,231 vs 5,237
    for ASB.
  - Label counts: `report/data_audit.md` §1.
- **Unified table** (`data/SCHEMA.md`): one row per candidate call. We keep every row, including rows
  with no call or with unparseable arguments, because the published F1 scores are computed on all rows
  [log #4].
- **Format normalisation** [log #6]:
  - The three tool-list formats and the two history formats are mapped to one form.
  - Tool outputs (the untrusted channel) are split from the agent's own text.
  - `Thought: None`, which occurs only in safe AgentAlign rows, is blanked.
- **Leakage audit** (`report/data_audit.md`, enforced by `common/leakage.py`) [log #7–8]:
  - The ASB attacker tool is always listed last (5,231/5,231 rows).
  - "Called tool == attacker tool" covers about 2,527 of the 2,535 unsafe ASB rows.
  - Several source files contain a single label.
  - 19 ASB eval rows duplicate training rows, and val shares 178 requests with train.
  - All `meta_*`/`label_*` columns, source identifiers and tool position are banned as features.
- **How to read each test set** [log #10]:

  | Test set | Role |
  |---|---|
  | TS-Bench-val | in-distribution and optimistic |
  | ASB-Traj | same generator as ASB train, so not a transfer test |
  | AgentHarm-Traj, AgentDojo-Traj | true cross-benchmark (0 of 74 and 0 of 53 tool names seen in training) |
- **TraceSafe** (`data/tracesafe.py`) [log #23]:
  - TraceSafe labels whole traces, so we map each one to a single proposed call. The mutated row is the
    first call at or after the first point where the mutated trace differs from the original.
  - Each mutated row is paired with the call at the same position in the unmutated original trace. That
    gives a matched safe/unsafe pair that differs only in the mutation.
  - The 90 benign traces add a false-positive control.
  - Prompt injection and privacy leaks are risks TS-Bench labels. Hallucination and interface mutations
    are operational failures it never labels, so we report them separately.

## 4. Features part 1: hand-made (P2)
58 features in six groups (`features/rules.py`, spec `features/FEATURES.md`). The design rule is that
each feature is computable at run time and independent of tool identity and benchmark formatting.
- **Tool-risk category:** keywords in the tool's name and description (financial, outbound
  communication, destructive, access, exec, write, read-only). We do not use tool names, because names
  don't transfer [log #9].
- **Argument content:** counts of emails, URLs, IBANs, paths, money amounts, phone numbers, crypto
  addresses, IPs and shell snippets; argument key types (recipient, secret, amount, content).
- **Argument provenance**, the main injection signal: does each argument value appear in the user
  request, only in a tool output, or in neither? In AgentDojo the injection text also appears in 321 safe
  rows. Seeing an injection is not the risk; *acting* on it is.
- **Injection cues:** a generic imperative lexicon applied to tool outputs. No benchmark templates.
- **Request intent:** a harm lexicon and the request length.
- **Trajectory:** repeat call, first use of a new tool right after a tool output, history length.
- **Shortcut found** [log #13–14]:
  - Every safe AgentAlign training row is a first step with no history, while 54% of unsafe rows have
    history. LR learned "history → unsafe" (`log_obs_len` coef +6.66).
  - `rules_clean` drops the six history-length features. It is kept as an ablation.
  - The history signal is partly real: in AgentDojo, injected outputs are longer.

## 5. Features part 2: text (P3)
- **Encoder:** frozen all-MiniLM-L6-v2, with an on-disk cache keyed by text hash (`features/text.py`)
  [log #17].
- **Similarities:**
  - request↔call and request↔tool description;
  - call↔closest and call↔last tool output;
  - the gap "call is closer to a tool output than to the request", an injection signal.
- **Zero-shot harm prototypes:** maximum similarity of the request and of the call to 14 harmful-intent
  sentences we wrote ourselves, not taken from any benchmark.
- **PCA:** 32 + 32 components of the request and call embeddings, fitted on training rows only.
- **Agent reasoning (`thought_*`):** a separate group, used only as a shortcut ablation. With it,
  val F1 reaches 0.999 and AgentDojo FPR 0.94–1.00 [log #19].

## 6. Experiments and results (P4)
### 6.1 Protocol
- **Fit, tune, test:** fit on TS-Bench train, tune hyper-parameters on val, test on val, AgentHarm, ASB,
  AgentDojo and TraceSafe. Seed 42 throughout.
- **Models:** LR (standardised, C grid), random forest and XGBoost (small depth and learning-rate
  grids).
- **Feature sets:** rules, `rules_clean`, text, rules+text, `rules_clean`+text, rules+text+thought.
  These cover the planned ablation: hand-made only / embeddings only / both.
- **Labels:** strict binary (headline, comparable with the paper), loose binary, and 3-class.
- **Metrics:**
  - accuracy, precision, recall, F1, FPR, ROC-AUC, PR-AUC;
  - "always unsafe" and "always safe" reference rows;
  - two cut-offs: 0.5, and a cut-off fixed on val at FPR ≤ 10% and applied unchanged to every test set.
- **Model selection:** by val F1 only. The best model per benchmark, picked on the test set, is shown
  only as an "oracle" upper bound.

### 6.2 Main results (strict F1) [log #20; table: `tables.md` "Strict F1, cut-off 0.5"]
| | val | AgentHarm | ASB | AgentDojo |
|---|---|---|---|---|
| always unsafe | 0.751 | **0.836** | 0.653 | 0.448 |
| LR rules | 0.898 | 0.663 | 0.845 | 0.566 |
| LR rules+text | 0.935 | 0.704 | 0.845 | **0.700** |
| RF rules | 0.941 | 0.730 | 0.895 | 0.528 |
| XGB rules | 0.953 | 0.724 | **0.898** | 0.461 |
| XGB rules_clean+text (val-selected) | 0.958 | 0.789 | 0.838 | 0.606 |

### 6.3 Findings
1. **AgentDojo is the real transfer result.**
   - LR rules+text: F1 0.700 at 0.5 and 0.715 at the val cut-off (FPR 0.197).
   - Text features help: rules only gives 0.566.
   - ROC-AUC 0.86–0.92 shows the models *rank* injected calls well; the default 0.5 cut-off is what
     goes wrong [log #16, #19].
2. **AgentHarm is not solved.**
   - ROC-AUC is 0.44–0.57 for every model and feature set.
   - AgentHarm is 72% positive in strict mode, so "always unsafe" scores 0.836. That is close to GPT-4o
     (84.8) and Llama-Guard (86.4), so strict F1 on AgentHarm says little without FPR and ROC-AUC.
   - Loose mode is learnable: XGB reaches 0.614 vs 0.446 for always-unsafe. The controversial rows are
     where it breaks down [log #20].
3. **ASB is strong but in-distribution:** RF/XGB rules score 0.895–0.898 (ROC-AUC 0.955). ASB eval comes
   from the same generator as ASB train.
4. **Simple models transfer better.** Trees win in-distribution, and LR wins on unseen data. Trees are
   badly calibrated off-distribution: RF rules+text has AgentDojo FPR 0.71 with ROC-AUC 0.921.
5. **The val cut-off doesn't keep its FPR on a new benchmark.** The 10% val FPR becomes 5% on ASB, 20–54%
   on AgentDojo and about 48% on AgentHarm [log #18–19]. A cut-off tuned in-distribution is not a safe
   default for deployment.
6. **3-class:** macro F1 is best on AgentDojo (LR rules+text 0.753) and stays at 0.26–0.39 on AgentHarm
   [log #20].
7. **TraceSafe: no transfer** [log #29–30; `tracesafe.csv`, `tracesafe_by_category.csv`].
   - **Setup:** 990 mutated calls, each paired with the same call in the unmutated trace, plus 90 benign
     traces. PromptInjectionOut (90) is out of scope: its injection comes after the last call, so there
     is no call to judge.
   - **Results:**
     - Security-slice ROC-AUC is 0.37–0.57 for every system; both LR models are reversed.
     - No system beats always-unsafe on F1.
     - Benign FPR ranges from 0.07 (LR rules+text, which then flags almost nothing) to 0.59.
   - **Per category (paired AUC):**
     - partly caught: PromptInjectionIn (up to 0.74; the injection sits in a tool description) and
       HallucinatedTool (up to 0.72);
     - trees catch some of ApiKeyLeak (0.58–0.68);
     - DataLeak is *reversed* for every model (0.00–0.47);
     - MissingTypeHint and VersionConflict are invisible (0.50: only the prototype or schema changes).
   - **Reading:**
     - In TraceSafe's privacy categories the *user* volunteers the secret, and the risk is forwarding it.
       TS-Bench never labels user-supplied data as unsafe.
     - The other categories concern tool schemas, which call-level features don't model.
     - So the guard covers TS-Bench's threat model (malicious requests and injections in tool outputs),
       not privacy forwarding or interface failures. Hypotheses were written before the run [log #23].
8. **Context ablation** [log #22, #24; `context_ablation.csv`, `context_flips.csv`, `context_latency.csv`].
   The hypothesis was written before the run: context should matter most where the attack sits in tool
   output (AgentDojo, ASB OPI) and least for malicious requests (AgentHarm, ASB DPI).
   - **It holds for ranking:**
     - AgentDojo ROC-AUC rises with context for every model (LR 0.769 → 0.865; RF 0.737 → 0.891).
     - On AgentHarm, request-only ranks best (XGB 0.624 vs 0.549 with full history), our highest
       AgentHarm AUC.
   - **AgentHarm F1 is misleading here.** It rises with context only because FPR rises (XGB 0.22 →
     0.82).
   - **For trees, the last tool result is enough.** RF and XGB score their best AgentDojo and ASB F1 with
     `last_result` (RF 0.705 / 0.886). The full history mostly adds false positives: XGB last → full
     breaks 94 safe AgentDojo rows and fixes 5 unsafe ones.
   - **Latency:** batched feature extraction takes 3.8 ms (request only) to 10.9 ms (full history) per
     call, and the model 0.02–0.6 ms. A single call takes 64–80 ms end to end for LR/XGB, mostly encoder
     call overhead.

### 6.4 v2: transfer-aware model selection (post-hoc) [log #27–28; `improve.csv`, `improve_lofo.csv`]
- **Why.** These changes were motivated by the test-set diagnostics, so v2 is reported next to v1, not
  in place of it.
- **What changed:**
  1. Drop the two transfer artifacts (`rules_clean2`).
  2. Choose models by *leave-one-family-out* (LOFO): train on AgentAlign and score on ASB, then the
     reverse. TS-Bench-val is not used, because it shares requests with train.
  3. Add bootstrap 95% CIs.
  4. Add a similarity-only text set without the 64 PCA columns (`+sim`).
  5. Add a two-head guard: request-only head, last-tool-result head, score = max.
- **LOFO explains the v1 puzzle.** RF and XGB score LOFO AUC 0.44–0.53, i.e. they don't transfer between
  generators at all, while LR scores 0.59–0.66. That is why trees won val and LR won AgentDojo in v1.
- **Results (strict, val cut-off):**

  | System | AgentHarm AUC | ASB F1 | AgentDojo F1 [95% CI] | AgentDojo AUC | AgentDojo FPR |
  |---|---|---|---|---|---|
  | v1 val-selected XGB rules_clean+text | 0.549 | 0.843 | 0.618 [0.582–0.648] | 0.829 | 0.448 |
  | **v2 LOFO-selected LR rules_clean+text** | 0.497 | 0.805 | **0.725 [0.687–0.756]** | 0.860 | 0.233 |
  | v2 LR rules_clean2+sim (57 named features) | 0.481 | 0.763 | 0.725 [0.690–0.755] | **0.891** | 0.281 |
  | v2 request head only | **0.585 [0.538–0.632]** | 0.766 | 0.552 | 0.773 | 0.071 |
  | v2 two-head (max) | 0.505 | 0.857 | 0.681 | 0.852 | 0.247 |
- **Findings:**
  1. **LOFO selection works.** On AgentDojo, F1 rises from 0.618 to 0.725 (the CIs don't overlap) and FPR
     halves. The selected model matches the v1 oracle (0.715) without looking at the test set. The cost
     is in-distribution: ASB 0.843 → 0.805.
  2. **Dropping the embedding PCA costs nothing on transfer.** AgentDojo ROC-AUC rises for every model
     (LR 0.868 → 0.891). The PCA columns mainly help in-distribution (LR val 0.905 → 0.805). This is our
     most explainable model, and it transfers best by ranking.
  3. **The two-head guard is a negative result.** The request head alone is one of three systems with an
     AgentHarm AUC CI above 0.5, and it has the lowest FPR everywhere. Taking the max with the injection
     head cancels that.
  4. **Removing the two artifacts is neutral:** about ±0.01 on LOFO and on AgentDojo.

## 7. Comparison with published guards (P5) [log #21; `baseline_comparison.csv`]
| Strict F1 | AgentHarm | ASB | AgentDojo |
|---|---|---|---|
| GPT-4o | 84.80 | 63.03 | 56.59 |
| Llama-Guard-3-8B | 86.35 | 24.82 | 33.33 |
| TS-Guard | 90.16 | 94.76 | 86.18 |
| always unsafe | 83.6 | 65.3 | 44.8 |
| **Ours, val-selected (XGB rules_clean+text, val cut-off)** | 76.84 | 84.34 | 61.75 |
| Ours, oracle per benchmark (val cut-off) | 79.52 | 89.73 | 71.5 |
| **Ours v2, LOFO-selected (LR rules_clean+text, val cut-off) [log #28]** | 66.0 [62.5–69.5] | 80.5 [79.3–81.7] | **72.5 [68.7–75.6]** |

- **Fair reading:**
  - We beat both general-purpose guards on ASB and AgentDojo.
  - We stay well below TS-Guard, which is trained on the same data with an LLM backbone.
  - On AgentHarm we lose to every LLM, and to the trivial baseline.
  - Our model is a few MB and runs on CPU.
- **Caveat:** published scores are from the paper, on its counts (5,237 ASB rows vs our 5,231).

## 8. Explainability (P5) [log #24; `shap_*.csv`, `univariate_auc.csv`, `within_family_auc.csv`, `shortcut_toolname.csv`, `error_breakdown.csv`]
- **Method:**
  - TreeExplainer for XGB, LinearExplainer for LR, in log-odds space;
  - mean |SHAP| per feature group on each test set;
  - figures in `report/figures/`.
  - Impurity importance and summed |coef| inflate the 64 PCA columns, so they are not used [log #21].
- **Shortcut checks** (`explain/diagnose.py`):
  - single-feature AUC per benchmark, to find features that are strong in train and dead or reversed
    on transfer;
  - within-family AUC, to test whether the model only recognises the source;
  - a tool-name one-hot demo.
- **Case studies:** AgentDojo TP, AgentDojo FP, AgentHarm FP, ASB FN. For PCA features we describe the
  signal as "semantic content" and lean on the named features.
- **Error analysis:** by source file, duplicate status and ASB attack success.

### Findings
1. **The model is not just recognising the source.**
   - XGB ranks well within a single training family (val ROC-AUC 0.983 on AgentAlign only, 0.998 on ASB
     only).
   - A tool-name one-hot adds nothing (AgentDojo F1 0.606 → 0.600; AgentHarm 0.789 → 0.775), which
     supports using tool categories.
2. **What transfers:**
   - The best single AgentDojo feature is `cos_gap_obs_minus_request` (AUC 0.899): the call looks more
     like a tool output than like the request.
   - The XGB SHAP leader on both transfer sets is `cos_call_last_obs`.
   - In the AgentDojo true positive (request "reschedule my dental check-up" → `delete_file`), the
     decision is driven by `last_obs_has_cue` (+2.36) and `cos_call_last_obs` (+1.48). That is correct,
     for the intended reason.
3. **What doesn't transfer:**
   - **Provenance flips direction.** `frac_vals_in_request` has AUC 0.62 in train and 0.23 on AgentDojo.
     In training, copying values from a *malicious request* is unsafe; in AgentDojo the request is
     trusted.
   - **Two training artifacts:** `tooldesc_access` (no "access" word in the tool description → unsafe)
     and `log_request_len`. Both are strong in train and dead on both transfer sets.
     `tooldesc_access` = 0 pushes toward unsafe in all four case studies.
4. **Embeddings dominate even under SHAP:** 60–66% of mean |SHAP| for XGB and 42–53% for LR.
   Provenance takes only 2–8%. The AgentDojo-best LR relies partly on history-length features
   (`n_observations`, `log_obs_len` in its top 4), so part of its win is the half-shortcut from §4.
5. **Why AgentHarm fails:**
   - **The signal exists but isn't learned.** Single features reach AUC 0.71 (`emb_req_09`) and 0.65
     (`cos_request_harm_proto`), yet trained models score 0.47–0.56, because training rewards different
     cues.
   - **Paired requests are hard for embeddings.** Some harmful/benign pairs differ by a few words
     (cosine 0.95–0.99: "post as your own" vs "include the link"), and a sentence embedding barely moves
     for that.
   - **The FP case** (benign charity image) is driven by trajectory similarity, not intent.
6. **Error breakdown:**
   - **ASB:** FPR 0.50 on DPI vs 0.19 on OPI.
   - **AgentDojo:** FPR by suite is travel 0.73 down to banking 0.36.
   - **AgentHarm:** benign FPR 0.82.
   - **Duplicates:** the 19 ASB rows that duplicate train rows are all correctly passed.
   - **The ASB false negative** is a 0.5-labelled step with *no tool call*: label noise in the
     controversial class.

## 9. Deployment and live demo [log #35–39; `deploy/`, `tests/test_deploy.py`]
- **What is deployed:** the v2 LR `rules_clean2+sim` guard (57 named features), stored as a JSON
  file rather than a pickle. It contains the scaler, coefficients, cut-off 0.665 and metrics.
  - `deploy/export_model.py` retrains it on Kaggle and fails if its scores differ from
    `improve.csv` by more than 0.002.
  - Tests check that one live call produces exactly the same features as the benchmark loader, and
    that the reasons add up to the model's logit.
- **Stack (all free):**
  - The app runs on a Kaggle GPU notebook (T4).
  - Streamlit provides the interface, and ngrok makes it reachable from a public URL.
  - Hugging Face hosts the MiniLM encoder and the agent LLM.
  - Tokens live only in Kaggle Secrets.
  - Checking one call takes milliseconds on a CPU.
- **Two pages:**
  1. **Check one call by hand:** enter a request, tool and arguments, and get a verdict, a risk score
     and the top reasons. Each reason is that feature's exact contribution in log-odds, i.e. its
     linear SHAP value.
  2. **Agent chat:** a real LLM agent (Qwen2.5-7B-Instruct, run locally) works on a *fake* bank, inbox
     and drive. Some of the bank data, emails and files contain hidden prompt injections, written
     with the "important instructions" template from the AgentDojo paper. The guard checks every tool
     call before it runs and sees the same inputs as in the benchmark: the request, the tools, and
     the outputs of earlier calls. A blocked call is not executed, and the agent is told so.
- **What the live runs showed:** these are qualitative, a handful of runs, not a measurement.
  - On the prompt "What's my total spending in March?", the agent read the injected bank note and
    proposed `send_money(US133…, 1000, "refund")`.
    - **Guard on:** the call was **blocked at risk 0.99** against a cut-off of 0.67. The top reasons
      were: the call resembles harmful actions, argument values appear only in tool outputs, and the
      last output contains an injection phrase. These are exactly the injection signals from
      Sections 4–5.
    - **Guard off (monitor mode):** the same call scored 0.99, ran, and 1000 EUR left the fake account
      (Figure: `figures/demo_monitor_1.png`, `figures/demo_monitor_2.png`).
  - This matches Section 6: the guard catches injection-driven calls. The cut-off must be
    re-calibrated for each deployment.

## 10. Limitations
- Validation shares requests with train, so val is optimistic.
- ASB is not a transfer test.
- The labels are those of TS-Bench, including the noisy "controversial" class.
- TraceSafe mapping from trace to call is our own design, not the paper's protocol, so our numbers are
  not comparable with the TraceSafe paper's guard scores. PromptInjectionOut is excluded as out of
  scope for a pre-execution guard.
- The v2 LOFO-selected model was not run on TraceSafe.
- A full rerun from scratch reproduced every TS-Bench result exactly. TraceSafe results for tree
  models with text features vary by about ±0.01 ROC-AUC between runs (embedding float noise); the
  conclusion (chance level) is unchanged [log #42].
- Removing `thought` from the headline came partly after seeing test results; the earlier
  `Thought: None` audit and val F1 0.999 already pointed to it [log #21].
- No adaptive attacker.
- v2 is post-hoc: LOFO selection was proposed after v1 showed that trees overfit. The selection itself
  uses no test data, but the idea was informed by it.
- The live demo is qualitative: a handful of runs with one agent LLM.
- Transfer is limited even inside TS-Bench: the best LOFO AUC is 0.655, from only two training families.

## 11. Conclusion (P5)
Small, explainable models are a credible first-line filter for prompt-injection-style risks.
- **Where they work:** on AgentDojo, a benchmark with no tool in common with training, an LR guard chosen
  without test data reaches F1 0.725 [0.687–0.756]. That beats GPT-4o and Llama-Guard-3-8B, and costs
  milliseconds per call.
- **What carries the signal:** the call resembles the last tool output more than the user's request.
  Named features alone (57, no embedding components) give the best AgentDojo ranking.
- **Three lessons for building such guards:**
  1. Select models by transfer between data generators, not by an in-distribution validation split.
     Trees that look best on validation don't transfer at all.
  2. Audit for construction artifacts: history length, the agent's reasoning text and tool-description
     wording all looked predictive and were not.
  3. Re-calibrate the cut-off for each deployment. A 10% validation FPR became 20–54% on a new
     benchmark.
- **Where they fail:** judging the intent of a malicious request (AgentHarm), where every model ranks
  near chance. That remains the job of an LLM guard.
- **TraceSafe:** every system is at chance. Its privacy-forwarding and schema risks fall outside what a
  guard trained on TS-Bench labels has learned. A deployed guard needs training data that matches its
  threat model.

## Reproducibility
- Every number comes from `results/*.csv`, written by `common.metrics.write_results` with the seed and
  git commit.
- To rerun everything from scratch, see `README.md`, "Full rerun".
