# Handoff: where the project stands (2026-12-13)

Read this first, then `CLAUDE.md` (the plan) and `report/decisions_log.md` (entries #1–#47: every decision, result and fix, in order).

## Status
- **Code and experiments: done and frozen.**
  - Every result CSV is committed in `results/`.
  - Every table in `report/tables.md` is generated from those CSVs with `python -m report.make_tables`.
- **Full rerun from scratch: done (#41–#42).**
  - `python -m common.full_rerun` runs every step and compares the outputs with the committed ones.
  - Every TS-Bench result was reproduced exactly.
  - The TraceSafe tree models vary by about ±0.01 AUC; the committed CSVs are kept.
- **Report: done (#47), in LaTeX** in `report/latex/`.
  - 30 pages, with an ESI-SBA cover; `main.pdf` is the built copy.
  - Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
  - The older Claude Doc version and `report/report_draft.md` are kept for reference.
- **Slides: done (#43–#45).**
  - `presentation/` is a 25-slide website. Press N for the speaker notes, which name the presenter (P1–P5).
  - **To present:** open `presentation/slides.html`, a single file with everything inlined that works offline. Copy it to a USB stick or the class PC.
  - After editing the slides, rebuild it with `python presentation/build_standalone.py`.
- **Deployment and live demo: done (#35–#40).**
  - `deploy/` holds the LR `rules_clean2+sim` guard as one JSON file and a Streamlit chat app.
  - `deploy/serve_kaggle.py` runs the app on Kaggle with ngrok.
  - In the live demo, Qwen2.5-7B is the agent in a fake world. The guard blocked an injected 1000 EUR transfer at 0.99 (#39).
  - See README "Deployment".
- **Names (#45):** the team and the supervisor are on the slides and in the report.

## Headline results (details in `report/tables.md`)
- **AgentDojo** (unseen benchmark): the v2 LR model selected by leave-one-family-out scores F1 0.725 [0.687–0.756].
- **AgentHarm:** the classifiers score at chance. The trivial "always unsafe" baseline reaches F1 0.836.
- **TraceSafe:** no transfer. On the security slice, ROC-AUC is 0.37–0.57.
- **Leave-one-family-out ROC-AUC:** trees score 0.44–0.53; logistic regression scores 0.59–0.66.
- **Cut-off transfer:** on a new benchmark, the cut-off chosen on validation gives an FPR of 20–54%.

## What is left
1. **Group on the report cover:** the ESI-SBA template has a line for it. The course (AI for Cybersecurity) and the date (14 December 2026) are filled in (#49).
2. **Who held which role (P1–P5).** It has not been recorded. The speaker notes use P1–P5, so map each role to a name before rehearsing.
3. **Section review.** Each person reads their own chapter of the LaTeX report and their slides.
4. **Rehearse and submit.** Before class, check that the live demo starts on Kaggle (GPU and ngrok).

## Kaggle workflow
All training runs on Kaggle, never locally. Locally, run only the tests (`pytest tests/`).

1. **Copy the notebook.** Copy `notebooks/00_kaggle_template.ipynb` into your own Kaggle account.
2. **Add secrets** (Add-ons → Secrets):
   - `GITHUB_TOKEN`: a read-only token with access to this private repo.
   - `HF_TOKEN`: a Hugging Face token.
3. **Unlock TraceSafe.** With the same Hugging Face account, open the TraceSafe dataset (`CyCraftAI/TraceSafe`) and click "Agree and access". Without this step, the download fails with **HTTP 403**. The fix is to accept the terms and make sure the token can read gated repos.
4. **Pull before every run.** Rerun the `git pull` cell before each run. If you skip it, Kaggle runs the old code (this happened twice). The cell prints the commit, so check it matches `git log -1` on GitHub.
5. **Run each step** with `!python -m <module>`, in the order of the README table.
6. **Zip and bring the outputs back:**
   - Zip the outputs with the command under the README table.
   - Download the zip.
   - Unzip it into the repo, then commit `results/`, `report/figures/`, `report/tables.md` and `report/data_audit.md`.
   - The browser once saved the file as `outputs .zip` (with a space), and a partial unzip once extracted only 9 of 24 files. Count the files after unzipping.

## Rules the project follows
- **No leakage.** `common/leakage.py` (`assert_no_leak`) must pass for every feature set.
- **Every reported table includes reference rows.** Always add the always_unsafe/always_safe rows and the ROC-AUC.
- **Numbers come from CSVs.** Every number comes from a CSV in `results/`. Never copy one by hand.
- **Seed 42 everywhere.**
- **Log every change** as a new entry in `report/decisions_log.md`, then commit and push.
- **No secrets in git.** Never commit tokens, and never put them in URLs or logs.
