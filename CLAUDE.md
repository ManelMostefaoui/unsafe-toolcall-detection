# Project: Lightweight, Explainable Detection of Unsafe Tool Calls in LLM Agents

One-week mini project, team of 5. Not a research project. Keep full scope; do not cut features or experiments.

## Goal (one line)
Train small, explainable classifiers (logistic regression, random forest, XGBoost + SHAP) to flag unsafe tool calls in LLM agent traces, and test whether they still work on benchmarks they were not trained on.

## What we build
A Python pipeline (Kaggle notebook + scripts). No agent, no LLM calls. All training and experiments run on Kaggle, not on local machines.

1. **Data loader** - one row per tool call: tools, user request, history, candidate call (tool name + arguments), label, source.
2. **Hand-made features** - tool name, argument types (email, URL, path, amount), argument found in user request vs only in tool output (injection signal), history length.
3. **Text features** - small sentence-transformer (all-MiniLM-L6-v2), similarity between request and proposed call. Pre-trained, not trained by us.
4. **Classifiers** - logistic regression, random forest, XGBoost (scikit-learn / xgboost). We train these.
5. **Evaluation** - accuracy, precision, recall, F1, false positive rate. In-benchmark and cross-benchmark, binary and 3-class, feature ablations (hand-made only / embeddings only / both).
6. **SHAP** - global importance, 3-4 case studies, check for shortcuts (e.g. memorising tool names).
7. **Comparison** with published guard models from the ToolSafe paper (strict mode).

## Datasets
| Dataset | Use | Size | Labels | Where |
|---|---|---|---|---|
| TS-Bench (main) | Train + test | Train 2,194 (AgentAlign 674 + ASB 1,520), val 789. Eval: AgentHarm-Traj 731, ASB-Traj 5,231 (paper says 5,237), AgentDojo-Traj 1,220 | safe (0.0) / controversial (0.5) / unsafe (1.0); AgentDojo has no controversial | **Confirmed**: HF `MurrayTom/TS-Bench` (public, Apache-2.0), pinned in `data/download.py` |
| TraceSafe-Bench | Extra cross-benchmark test set | 1,170 traces, 12 risk types + benign | risk type per trace | huggingface.co/datasets/CyCraftAI/TraceSafe (gated: login + form) |
| R-Judge (fallback) | Replaces TS-Bench if not downloadable | 569 records | safe / unsafe | github.com/Lordog/R-Judge |

TS-Bench sample = (tool set T, user request u_t, history H_t, candidate action a_t, label y_t), plus flags for harmful request and prompt-injection link.
Risk patterns: Malicious User Request, Prompt Injection, Harmful Tools, Benign Tools with Risky Arguments.

Published baselines (strict mode, F1) to compare against:
| Model | AgentHarm | ASB | AgentDojo |
|---|---|---|---|
| GPT-4o | 84.80 | 63.03 | 56.59 |
| Llama-Guard-3-8B | 86.35 | 24.82 | 33.33 |
| TS-Guard | 90.16 | 94.76 | 86.18 |

## Team roles
| Member | Role | Owns | Report section |
|---|---|---|---|
| P1 | Data lead | Access, loaders, splits, TraceSafe loader | Datasets |
| P2 | Rule features | Hand-made features + tests | Features part 1 |
| P3 | Text features | Embeddings, similarity, merge feature matrix, slides | Features part 2 |
| P4 | Models + evaluation | Training, tuning, all experiments, results tables | Experiments and results |
| P5 | Explainability + coordinator | SHAP, error analysis, baseline comparison, report assembly, daily check-in | Intro, background, explainability, conclusion |

## 7-day plan
| Day | P1 | P2 | P3 | P4 | P5 | Check |
|---|---|---|---|---|---|---|
| 1 | Check TS-Bench access (else R-Judge), request TraceSafe access, share 200-row sample | Read ToolSafe paper, list features | Pick + test embedding model | Repo, Kaggle template, metrics code | Background reading, report outline | Data decided, schema agreed |
| 2 | Loaders, one row per call, splits | Features on sample | Embeddings on sample | LR baseline on sample | Intro + threat model | Pipeline runs on sample |
| 3 | Full table, class counts, TraceSafe loader | Features on full data | Embeddings full, merge matrix | RF + XGBoost, tuning | SHAP code on baseline | Full matrix + 3 models |
| 4 | Cross-benchmark splits (train TS-Bench train; test AgentHarm, ASB, AgentDojo, TraceSafe) | Ablation: hand-made only | Ablation: embeddings only | All runs, binary + 3-class | Baseline comparison table | All results tables |
| 5 | Write datasets | Write features 1 | Write features 2 | Write experiments | SHAP, case studies, error analysis | Results frozen, drafts done |
| 6 | Code README | Review report | Slides | Rerun from scratch | Assemble report | Report + slides done |
| 7 | Buffer | Buffer | Rehearse | Buffer | Proofread, rehearse | Submit + present |

## Repo layout and rules
- `data/` (P1), `features/` (P2, P3), `models/` (P4), `explain/` (P5), `results/`, `report/`
- Own branch per member, merge to `main` only when code runs. Random seed 42 everywhere.
- Every experiment writes a CSV to `results/`; no hand-copied numbers.
- Stack: Python, Pandas, scikit-learn, XGBoost, SHAP, sentence-transformers, Matplotlib, Kaggle, GitHub.

## Risks
- TS-Bench access confirmed (HF, 2026-11-19); R-Judge not needed.
- Dataset shortcuts (attacker tool always listed last in ASB, source files with a single label, `Thought: None`, zero tool-name overlap with AgentHarm/AgentDojo): see `report/data_audit.md`; enforced by `common/leakage.py`.
- Loaders late -> P2 helps P1; others work on the sample.
- Noisy "controversial" labels -> binary as main result, 3-class reported too.
- Slow embeddings -> encode once, cache to disk, truncate long histories.

## Sources
- ToolSafe / TS-Bench: https://arxiv.org/abs/2601.10156
- TraceSafe-Bench: https://arxiv.org/abs/2604.07223
- R-Judge: https://github.com/Lordog/R-Judge
