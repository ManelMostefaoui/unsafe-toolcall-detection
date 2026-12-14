import sys
from pathlib import Path

# Make the repo root importable first (package names like `data`/`models` are generic).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
