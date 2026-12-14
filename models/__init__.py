"""Classifiers and experiments (P4): logistic regression, random forest, XGBoost.

Rules for every training script:
  * common.config.set_seed() first; random_state=SEED on every estimator.
  * Fit on split == "train", tune on split == "val" (val shares requests with train,
    so val scores are optimistic; group by `group_id` for any CV).
  * common.leakage.assert_no_leak(X.columns) right before fit.
  * Headline label = label_strict. Also report loose + 3class.
  * Write every result with common.metrics.write_results(...).
  * Report ASB-Traj as "same-generator" and AgentHarm / AgentDojo as "true transfer".
"""
