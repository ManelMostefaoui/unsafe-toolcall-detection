"""Feature extraction (P2: hand-made rules, P3: sentence-transformer text features).

Spec: features/FEATURES.md. Planned modules:
    features/rules.py   build_rule_features(df) -> DataFrame   (P2)
    features/text.py    build_text_features(df) -> DataFrame   (P3, cached)
    features/matrix.py  build_matrix(df, groups=("rules","text")) -> X  (P3)
"""
