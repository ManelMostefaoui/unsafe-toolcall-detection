"""Day-6 full rerun from scratch, in one command, with an automatic check.

    !python -m common.full_rerun

1. Keeps a copy of the committed outputs (results/*.csv, report/tables.md, report/data_audit.md).
2. Runs every step of the README "Full rerun" table, in order.
3. Compares each new file with the committed one and prints one verdict line per file, then a final
   ALL MATCH / CHECK verdict. Ignored: git_commit, written_at and timing columns (latency varies by
   machine).
4. Writes results/rerun_check.csv and /kaggle/working/outputs.zip (or ./outputs.zip off Kaggle).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import REPO_ROOT, RESULTS_DIR

STEPS = [
    ("1 data.tsbench", ["data.tsbench"]),
    ("2 data.audit", ["data.audit"]),
    ("3 models.run_all", ["models.run_all"]),
    ("4 models.compare_baselines", ["models.compare_baselines"]),
    ("5 explain.diagnose", ["explain.diagnose"]),
    ("6 explain.shap_analysis", ["explain.shap_analysis"]),
    ("7 models.context_ablation", ["models.context_ablation"]),
    ("8 data.tracesafe --inspect", ["data.tracesafe", "--inspect"]),
    ("9 models.eval_tracesafe", ["models.eval_tracesafe"]),
    ("9b models.improve", ["models.improve"]),
    ("10 report.make_tables", ["report.make_tables"]),
]
TEXT_FILES = ["report/tables.md", "report/data_audit.md"]
IGNORE_COLS = {"git_commit", "written_at"}
TIMING_WORDS = ("latency", "_ms", "ms_", "seconds", "_sec", "time")
EXACT, CLOSE = 1e-9, 1e-3


def _ignored(col: str) -> bool:
    c = col.lower()
    return col in IGNORE_COLS or any(w in c for w in TIMING_WORDS)


def compare_csv(old: Path, new: Path) -> tuple[str, str]:
    """-> (verdict, detail). verdict: same | same (float noise <=1e-3) | DIFFERENT | NOT RERUN."""
    if not new.exists():
        return "MISSING", "no new file"
    if old.exists() and new.stat().st_mtime == old.stat().st_mtime:
        return "NOT RERUN", "file unchanged on disk"
    a, b = pd.read_csv(old), pd.read_csv(new)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "DIFFERENT", f"shape/columns {a.shape} -> {b.shape}"
    worst, where = 0.0, ""
    for col in a.columns:
        if _ignored(col):
            continue
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            nan_mismatch = np.isnan(xv) != np.isnan(yv)
            if nan_mismatch.any():
                return "DIFFERENT", f"{col}: missing values differ"
            d = np.nanmax(np.abs(xv - yv)) if len(xv) and not np.isnan(xv).all() else 0.0
            if d > worst:
                worst, where = float(d), col
        elif not x.fillna("").astype(str).equals(y.fillna("").astype(str)):
            return "DIFFERENT", f"{col}: text values differ"
    if worst <= EXACT:
        return "same", ""
    if worst <= CLOSE:
        return "same (float noise)", f"max diff {worst:.1e} in {where}"
    return "DIFFERENT", f"max diff {worst:.4f} in {where}"


def compare_text(old: Path, new: Path) -> tuple[str, str]:
    if not new.exists():
        return "MISSING", "no new file"
    a, b = old.read_text().splitlines(), new.read_text().splitlines()
    changed = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    return ("same", "") if changed == 0 else ("DIFFERENT", f"{changed} lines differ")


def main() -> None:
    before = Path(tempfile.mkdtemp(prefix="before_rerun_"))
    shutil.copytree(RESULTS_DIR, before / "results")
    for f in TEXT_FILES:
        (before / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / f, before / f)

    status = []
    for label, args in STEPS:
        t0 = time.time()
        print(f"\n===== step {label} =====", flush=True)
        rc = subprocess.call([sys.executable, "-m", *args], cwd=REPO_ROOT)
        mins = (time.time() - t0) / 60
        status.append((label, rc, mins))
        print(f"===== step {label}: {'OK' if rc == 0 else f'FAILED (exit {rc})'} in {mins:.1f} min =====",
              flush=True)

    rows = []
    for old in sorted((before / "results").glob("*.csv")):
        v, d = compare_csv(old, RESULTS_DIR / old.name)
        rows.append({"file": f"results/{old.name}", "verdict": v, "detail": d})
    for f in TEXT_FILES:
        v, d = compare_text(before / f, REPO_ROOT / f)
        rows.append({"file": f, "verdict": v, "detail": d})
    check = pd.DataFrame(rows)
    check.to_csv(RESULTS_DIR / "rerun_check.csv", index=False)

    out = Path("/kaggle/working/outputs.zip") if Path("/kaggle/working").exists() else REPO_ROOT / "outputs.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [*RESULTS_DIR.glob("*.csv"), *(REPO_ROOT / "report/figures").glob("*"),
                  *(REPO_ROOT / f for f in TEXT_FILES)]:
            if p.is_file():
                z.write(p, p.relative_to(REPO_ROOT))

    print("\n\n================ RERUN SUMMARY (paste from here) ================")
    for label, rc, mins in status:
        print(f"step {label:<30} {'OK' if rc == 0 else 'FAILED'}  {mins:5.1f} min")
    print()
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 60):
        print(check.to_string(index=False))
    failed = [s for s in status if s[1] != 0]
    bad = check[check.verdict.isin(["DIFFERENT", "MISSING"])]
    print("\nVERDICT:", "ALL MATCH" if not failed and bad.empty
          else f"CHECK: {len(failed)} failed steps, {len(bad)} files differ")
    print(f"outputs zip: {out}")


if __name__ == "__main__":
    main()
