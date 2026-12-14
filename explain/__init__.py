"""Explainability (P5): SHAP global importance, case studies, shortcut checks,
baseline comparison.

Shortcut checks to run (see report/data_audit.md for why):
  * Does a tool-name one-hot model win in-benchmark but collapse on AgentHarm/AgentDojo?
  * Are top SHAP features source fingerprints (tool count, format cues, templates)?
  * Break errors down by meta_source_file and meta_dup_of_train.
Per-row TS-Guard predictions exist in the ToolSafe GitHub repo
(guardian_test_logs/*/TS-Guard/preds.json). Check row alignment first: the paper
has 5,237 ASB rows and the HF release has 5,231.
"""
