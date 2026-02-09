"""
Project entry point.

- Keeps strategy code unchanged (expects "TXF_60.csv" in working directory).
- Ensures a runnable, repo-friendly layout where data lives under ./data.

Behavior:
- If ./TXF_60.csv is missing and ./data/TXF_60.csv exists, it copies it to ./TXF_60.csv
  for compatibility with the strategy script.

Usage:
    python scripts/run.py
"""
from __future__ import annotations

import shutil
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
strategy = ROOT / "src" / "strategy_pipeline.py"

data_src = ROOT / "data" / "TXF_60.csv"
data_dst = ROOT / "TXF_60.csv"

if not data_dst.exists():
    if data_src.exists():
        shutil.copy2(data_src, data_dst)
    else:
        raise FileNotFoundError(
            "Missing data file. Expected either:\n"
            f"  - {data_dst} (repo root)\n"
            f"  - {data_src} (recommended location)\n"
            "Place TXF_60.csv under ./data and rerun."
        )

# Run the unchanged pipeline
sys.path.insert(0, str(ROOT))
runpy.run_path(str(strategy), run_name="__main__")
