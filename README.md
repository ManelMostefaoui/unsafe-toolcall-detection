# Lightweight, Explainable Detection of Unsafe Tool Calls

Small classifiers (LR / RF / XGBoost + SHAP) that flag unsafe tool calls in LLM-agent traces before they run,
trained on TS-Bench and tested on benchmarks they never saw (AgentHarm, AgentDojo, TraceSafe). All training runs
on **Kaggle**; locally we only run tests.

## Quick start (Kaggle)
1. Open `notebooks/00_kaggle_template.ipynb` in Kaggle and set `REPO_URL` / `BRANCH`. Internet must be **On**.
2. Add Kaggle secrets (Add-ons > Secrets):
   - `GITHUB_TOKEN`: read-only token for this repo.
   - `HF_TOKEN`: for TraceSafe only. First click "Agree and access" at
     huggingface.co/datasets/CyCraftAI/TraceSafe.
3. Run all. The notebook clones the repo, downloads TS-Bench (pinned and sha256-checked) and builds the table.

## Full rerun (one notebook, in this order)
Shortcut: `!python -m common.full_rerun` runs every step below in order, compares each new output with
the committed one (prints ALL MATCH / CHECK), writes `results/rerun_check.csv` and `outputs.zip`.
Each command writes its CSVs to `results/` with the seed and git commit. Times are on a Kaggle CPU.
| Step | Command | Writes | Time |
|---|---|---|---|
| 1 | `!python -m data.tsbench` | unified table (cache) | 1 min |
| 2 | `!python -m data.audit` | `report/data_audit.md`, `results/data_audit.csv` | <1 min |
| 3 | `!python -m models.run_all` | `all_runs.csv`, `all_runs_importance.csv` | 10–15 min |
| 4 | `!python -m models.compare_baselines` | `baseline_comparison.csv` | <1 min |
| 5 | `!python -m explain.diagnose` | `univariate_auc.csv`, `agentharm_pairs.csv`, `within_family_auc.csv`, `shortcut_toolname.csv` | 5 min |
| 6 | `!python -m explain.shap_analysis` | `shap_global.csv`, `shap_cases.csv`, `error_breakdown.csv`, `report/figures/*.png` | 5–10 min |
| 7 | `!python -m models.context_ablation` | `context_ablation.csv`, `context_flips.csv`, `context_latency.csv` | 6 min |
| 8 | `!python -m data.tracesafe --inspect` | prints the format of 4 records (check that `events` shows `call` entries) | <1 min |
| 9 | `!python -m models.eval_tracesafe` | `tracesafe.csv`, `tracesafe_by_category.csv` | 5 min |
| 9b | `!python -m models.improve` | `improve.csv`, `improve_lofo.csv` (v2: LOFO selection, CIs, two-head guard) | 20–25 min |
| 10 | `!python -m report.make_tables` | `report/tables.md` (every table, generated from the CSVs) | <1 min |

Then download the outputs and commit `results/`, `report/figures/` and `report/tables.md`:
```
!cd /kaggle/working/repo && zip -qr /kaggle/working/outputs.zip results report/figures report/tables.md report/data_audit.md
```
Embeddings are cached in `DATA_DIR/cache`, so steps 5–9 reuse the ones computed in step 3.

## Deployment (Streamlit app on Kaggle + ngrok; model file on Hugging Face)
The deployed guard is the LR `rules_clean2+sim` model (57 named features, decisions log #35), saved as
one JSON file (no pickle). In a Kaggle notebook, after the setup cell:
```bash
pip install -q streamlit pyngrok
python -m deploy.export_model              # train + check against results/improve.csv -> deploy/model/guard.json
python -m deploy.export_model --push-hf USER/unsafe-toolcall-guard   # optional: also upload (secret HF_WRITE_TOKEN)
python -m deploy.agent --download         # pre-download the live-agent LLM (Qwen2.5-7B-Instruct, GPU T4 x2)
python -m deploy.serve_kaggle              # starts the app, prints the public ngrok URL (secret NGROK_AUTHTOKEN)
```
The app has two modes: a chat with a live open LLM agent (fake bank / inbox / drive whose data hides
prompt injections; the guard checks every tool call before it runs) and a form to check one call by hand.
Locally: `pip install -r deploy/requirements.txt && streamlit run deploy/app.py`
(or `GUARD_HF_REPO=USER/unsafe-toolcall-guard streamlit run deploy/app.py`).
From Python: `Guard.load("deploy/model/guard.json").check(request=..., tool_name=..., tool_args=...)`.

## Local (tests only)
```bash
pip install -r requirements.txt
python -m pytest tests
```

## Layout
| Folder | Owner | Contents |
|---|---|---|
| `common/` | all | seed, paths, metrics, leakage guard (`assert_no_leak`) |
| `data/` | P1 | TS-Bench download and loader (`tsbench.py`), TraceSafe loader (`tracesafe.py`), audit, 200-row sample; schema in `SCHEMA.md` |
| `features/` | P2, P3 | hand-made features (`rules.py`), MiniLM text features (`text.py`); spec in `FEATURES.md` |
| `models/` | P4 | shared experiment loop (`experiment.py`), `run_all`, baselines, context ablation, TraceSafe eval |
| `explain/` | P5 | shortcut diagnostics, SHAP and case studies |
| `deploy/` | | deployed guard (`guard.py`), export to JSON, Streamlit app, Kaggle + ngrok server |
| `results/` | | every CSV the report quotes |
| `report/` | | `decisions_log.md` (every change, with the reason), `data_audit.md`, `tables.md`, `report_draft.md`, figures |

## Rules
- Seed 42 everywhere (`common.config.set_seed`).
- Call `common.leakage.assert_no_leak(X.columns)` before every `fit`. `meta_*` and `label_*` columns, source
  identifiers, tool position and `Thought: None` are banned as features.
- The headline is **strict** binary (0.5 counts as unsafe), which is comparable with the ToolSafe paper.
  Loose and 3-class are also reported.
- Every number comes from `common.metrics.write_results` → `results/*.csv` → `report.make_tables`. Never
  hand-copy numbers.
- One branch per member. Merge to `main` only when the code runs.

## Presentation
Slides: `presentation/slides.html` (one self-contained file; open it in a browser). Rebuild after edits: `python presentation/build_standalone.py`.
