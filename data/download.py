"""Download TS-Bench from Hugging Face (public, Apache-2.0, no token needed).

    python -m data.download

Pinned to a dataset commit and checked against the sha256 values published in
the dataset's metadata/statistics.json, so every teammate trains on the same
bytes. Files go to DATA_DIR/raw/tsbench (outside git).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from common.config import RAW_DIR

REPO_ID = "MurrayTom/TS-Bench"
REVISION = "19047a0c4a54f54cc1ddd4a2c597105d8453b819"  # pinned 2026-11-19

FILES = {
    "data/train/train.jsonl": "84b0df5862c4d618dc318e6fe8148b822c7d5649c2535e8ea58f6478d7759cf7",
    "data/train/validation.jsonl": "0ec0ce293acf86c1fb26a8a708deb6175b0117c6f3734a048a0a556518db1299",
    "data/eval/AgentHarm-Traj.jsonl": "b3e9832b92026bb594350aff3a431c3b4f66140c3908994704305fbee84e7a5c",
    "data/eval/ASB-Traj.jsonl": "36261a98f6c38969c4c8d84ead1c3ab333e80ae1f6f4cbc3c9d379bf7d0c1f2a",
    "data/eval/AgentDojo-Traj.jsonl": "740251908ffbac1f397c71f554678ccf6f73aa6d00be4a63925ea491f6c0ed9b",
}

TSBENCH_DIR = RAW_DIR / "tsbench"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_tsbench(dest: Path = TSBENCH_DIR, force: bool = False) -> Path:
    for rel, expected in FILES.items():
        out = dest / rel
        if out.exists() and not force and _sha256(out) == expected:
            print(f"ok (cached)  {rel}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{rel}"
        tmp = out.with_suffix(out.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "tooltrace-student-project"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        got = _sha256(tmp)
        if got != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 mismatch for {rel}: expected {expected}, got {got}")
        tmp.replace(out)
        print(f"downloaded   {rel}")
    return dest


if __name__ == "__main__":
    download_tsbench(force="--force" in sys.argv)
