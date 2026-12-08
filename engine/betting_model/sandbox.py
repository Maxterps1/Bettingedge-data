"""Run a backtest or retune against a COPY of calibration.json so the live file is never touched mid-run.

`use_sandbox(dir)` copies calibration.json (and calibration_nba_stats.json) into `dir` and points every module that reads
or writes calibration at the copy. Live runs (run_daily, monitor) keep reading the real file the whole time.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import ROOT

LIVE = ROOT / "calibration.json"


def use_sandbox(directory: Path) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("calibration.json", "calibration_nba_stats.json"):
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, directory / name)
    path = directory / "calibration.json"
    from . import backtest, injuries, model
    for mod in (model, injuries, backtest):
        mod.PARAMS_FILE = path
    return path
