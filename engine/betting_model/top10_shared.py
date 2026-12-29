"""Small shared snapshot so local runs and GitHub Actions rank the same full-model output."""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import ROOT, REPORTS

PT = ZoneInfo("America/Los_Angeles")
REL = Path("engine/history/top10_shared.json.gz")
_cache: dict = {}


def default_repo() -> Path:
    env = os.environ.get("BE_DATA_REPO")
    if env:
        return Path(env)
    if ROOT.name == "engine" and (ROOT.parent / "games.json").exists():
        return ROOT.parent
    return Path("/workspace/bettingedge-data-repo")


def read(repo: Path | str) -> dict:
    p = Path(repo) / REL
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if key not in _cache:
            doc = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
            if not isinstance(doc, dict):
                return {}
            if len(_cache) > 8:
                _cache.clear()
            _cache[key] = doc
        return _cache[key]
    except (OSError, ValueError, EOFError):
        return {}


def save(repo: Path | str, now: dt.datetime, reports: Path = REPORTS) -> dict:
    """Merge newest local reports into the shared snapshot. Only writes inside a real data checkout."""
    repo = Path(repo)
    prev = read(repo)
    if not (repo / "engine").is_dir():
        return prev
    days = [(now.astimezone(PT) + dt.timedelta(days=off)).strftime("%Y-%m-%d") for off in (-1, 0, 1)]
    runs = {d: v for d, v in (prev.get("runs") or {}).items() if d in days}
    for d in days:
        f = Path(reports) / d / f"all_markets_{d}.csv"
        if not f.exists() or f.stat().st_size <= 1:
            continue
        mt = f.stat().st_mtime
        if d not in runs or mt > float(runs[d].get("generated_at", 0)):
            import pandas as pd
            try:
                df = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue
            if df.empty:
                continue
            runs[d] = {"generated_at": mt, "csv": f.read_text()}
    doc = {"version": 1, "runs": runs}
    # Conference mapping used by the live ranking signals; keeps cold backup runs independent of BartTorvik.
    try:
        from . import ncaab_tiers
        cm = ncaab_tiers.conference_map()
    except Exception:
        cm = {}
    if cm:
        doc["conferences"] = cm
    elif prev.get("conferences"):
        doc["conferences"] = prev["conferences"]
    if doc != prev:
        p = repo / REL
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
        os.replace(tmp, p)
    return doc
