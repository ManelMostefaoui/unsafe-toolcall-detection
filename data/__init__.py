"""Data loading (P1). Entry points:

    python -m data.download      # fetch TS-Bench (pinned, checksummed)
    python -m data.tsbench       # build the unified one-row-per-call table
    python -m data.audit         # counts, contamination, shortcut checks
    python -m data.make_sample   # 200-row shared dev sample

In code:  from data.tsbench import load_tsbench
"""
