"""Pinnacle-as-anchor test (added 2026-12-15). Runs inside the weekly retune; PENDING until 14 days of Pinnacle closing history exist.

Question: is Pinnacle's no-vig number a better anchor than our current market blend (Action Network consensus, no-vig) at
  (a) predicting the CLOSING line (Pinnacle's last number before the start): probability error and spread / total error, and
  (b) predicting RESULTS: log loss and Brier of the home win probability, and absolute error of the posted spread / total vs the final score.
Anchors are read about 3 hours before the start (last snapshot at or before start - 3 h) so they are genuine pregame numbers.
Data: history/sharp_lines.sqlite (Pinnacle rows logged on every box push and hourly backup run since Dec 14, 2026), history/lines.sqlite
(consensus snapshots) and final scores from ESPN. Result file: history/pinnacle_anchor.json; results.json "pinnacle_anchor".
Status "pending" (with days_so_far) until MIN_DAYS distinct game days have a Pinnacle closing snapshot; then "tested" with the numbers.
Adopt rule (not applied automatically): Pinnacle anchor must beat the consensus on closing-line error AND results log loss out of sample.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT
from .odds import no_vig

SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
LINES_DB = ROOT / "history" / "lines.sqlite"
OUT = ROOT / "history" / "pinnacle_anchor.json"
MIN_DAYS = 14
ANCHOR_HOURS = 3.0
CLOSE_MAX_HOURS = 6.0       # a "closing" Pinnacle snapshot must be within this many hours before the start
MIN_GAMES = 150


def _am(v):
    try:
        f = float(str(v).replace("+", ""))
        return f if abs(f) >= 100 else None
    except (TypeError, ValueError):
        return None


def _nv_home(a, b):
    a, b = _am(a), _am(b)
    if a is None or b is None:
        return None
    return float(no_vig(a, b)[0])


CONS_COLS_Q = "SELECT ts, sport, an_id, start_utc, home, away, spread_home, total, p_home FROM cons WHERE start_utc IS NOT NULL"


def consensus_snapshots(lines_db: Path = LINES_DB, hist_dir: Path | None = None) -> pd.DataFrame:
    """Consensus line snapshots from history/lines.sqlite plus the copies committed to the data repo
    (history/backup_lines.json.gz and history/near_close/*.json.gz). Dec 21 2026: lines.sqlite is not committed and the
    box copy stopped at Dec 19 while the backup was offline, so the Pinnacle check counted 0 game days even though
    Pinnacle closing lines were being logged."""
    import gzip
    hist_dir = Path(hist_dir or (ROOT / "history"))
    parts = []
    if Path(lines_db).exists():
        try:
            l = sqlite3.connect(lines_db)
            parts.append(pd.read_sql(CONS_COLS_Q, l))
            l.close()
        except Exception:
            pass
    cols = ["ts", "sport", "an_id", "start_utc", "home", "away", "spread_home", "total", "p_home"]
    dirs = [hist_dir]
    import os
    repo_hist = Path(os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")) / "engine" / "history"
    if repo_hist.resolve() != hist_dir.resolve() and repo_hist.exists():
        dirs.append(repo_hist)     # the box keeps its own history/; the committed backup copies live in the data repo
    files = [d / "backup_lines.json.gz" for d in dirs] + [f for d in dirs for f in sorted((d / "near_close").glob("*.json.gz"))]
    for f in files:
        if not f.exists():
            continue
        try:
            d = json.load(gzip.open(f, "rt"))
            cc = list(d.get("cons_cols") or [])
            rows = d.get("cons") or []
            if cc and rows:
                df = pd.DataFrame(rows, columns=cc)
                df = df[[c for c in cols if c in df]]
                parts.append(df[df.start_utc.notna()])
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    cons = pd.concat(parts, ignore_index=True).drop_duplicates(["ts", "sport", "an_id"])
    cons["sport"] = cons.sport.astype(str).str.lower()
    return cons


def attach_starts(pin: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Give each Pinnacle snapshot the start time of its game: the logged start when present (tip_time, logged from
    Dec 21 2026), else the consensus game with the same teams whose start is the first one at or after the snapshot
    (within 4 days). Before, snapshots were joined to every meeting of the same teams."""
    pin = pin.copy()
    logged = pd.to_datetime(pin["start"].replace("", None), utc=True, errors="coerce") if "start" in pin else pd.Series(
        pd.NaT, index=pin.index)
    pin["start"] = logged
    idx: dict = {}
    for g in games.itertuples(index=False):
        idx.setdefault((g.sport, g.home, g.away), []).append((g.start, g.an_id))
    starts, ids = [], []
    for r in pin.itertuples(index=False):
        cands = sorted(idx.get((r.sport, r.home, r.away), []), key=lambda x: x[0])
        if pd.notna(r.start):
            near = [c for c in cands if abs((c[0] - r.start).total_seconds()) <= 6 * 3600]
            starts.append(r.start)
            ids.append(near[0][1] if near else None)
            continue
        nxt = [c for c in cands if r.t - pd.Timedelta(hours=1) <= c[0] <= r.t + pd.Timedelta(days=4)]
        starts.append(nxt[0][0] if nxt else pd.NaT)
        ids.append(nxt[0][1] if nxt else None)
    pin["start"] = pd.to_datetime(pd.Series(starts, index=pin.index), utc=True)
    pin["an_id"] = ids
    return pin


def load(sharp_db: Path = SHARP_DB, lines_db: Path = LINES_DB) -> pd.DataFrame:
    """One row per (sport, home, away, start): Pinnacle anchor and close, consensus anchor, all timestamps."""
    if not Path(sharp_db).exists():
        return pd.DataFrame()
    s = sqlite3.connect(sharp_db)
    pin = pd.read_sql("SELECT * FROM ref WHERE book='Pinnacle'", s)
    s.close()
    if pin.empty:
        return pd.DataFrame()
    cons = consensus_snapshots(lines_db, Path(sharp_db).resolve().parent)
    if cons.empty:
        return pd.DataFrame()
    pin["t"] = pd.to_datetime(pin.ts, utc=True)
    cons["t"] = pd.to_datetime(cons.ts, utc=True)
    cons["start"] = pd.to_datetime(cons.start_utc, utc=True, errors="coerce")
    games = cons.drop_duplicates(["sport", "home", "away", "start"])[["sport", "home", "away", "start", "an_id"]].dropna(subset=["start"])
    pin["sport"] = pin.sport.astype(str).str.lower()
    pin = attach_starts(pin, games)
    pin = pin[pin.an_id.notna() & pin.start.notna()]
    if pin.empty:
        return pd.DataFrame()
    pin = pin[pin.t <= pin.start]
    rows = []
    for (sport, home, away, start, an_id), g in pin.groupby(["sport", "home", "away", "start", "an_id"]):
        g = g.sort_values("t")
        close = g.iloc[-1]
        if (start - close.t).total_seconds() / 3600 > CLOSE_MAX_HOURS:
            continue
        cut = start - pd.Timedelta(hours=ANCHOR_HOURS)
        early = g[g.t <= cut]
        c = cons[(cons.sport == sport) & (cons.an_id == an_id)].sort_values("t")
        cc = c[c.t <= cut]
        if early.empty or cc.empty:
            continue
        a, k = early.iloc[-1], cc.iloc[-1]
        rows.append({"sport": sport, "home": home, "away": away, "start": start,
                     "pin_close_p": _nv_home(close.ml_home, close.ml_away), "pin_close_spread": close.spread_home, "pin_close_total": close.total,
                     "pin_p": _nv_home(a.ml_home, a.ml_away), "pin_spread": a.spread_home, "pin_total": a.total,
                     "mkt_p": k.p_home, "mkt_spread": k.spread_home, "mkt_total": k.total,
                     "pin_age_h": (start - a.t).total_seconds() / 3600, "pin_close_age_h": (start - close.t).total_seconds() / 3600})
    return pd.DataFrame(rows)


def days_with_close(sharp_db: Path = SHARP_DB, lines_db: Path = LINES_DB) -> tuple[int, str | None, int]:
    """(distinct Pacific game days with a Pinnacle closing snapshot, first snapshot date, games with a close)."""
    d = load(sharp_db, lines_db)
    s = sqlite3.connect(sharp_db) if Path(sharp_db).exists() else None
    first = None
    if s is not None:
        first = s.execute("SELECT min(ts) FROM ref WHERE book='Pinnacle'").fetchone()[0]
        s.close()
    if d.empty:
        return 0, (first or "")[:10] or None, 0
    days = d.start.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d").nunique()
    return int(days), (first or "")[:10] or None, int(len(d))


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(d: pd.DataFrame, results: pd.DataFrame) -> dict:
    """d from load(); results: columns sport, home, away, date?, home_score, away_score (matched by normalized names)."""
    from .actionnetwork import _n
    out: dict = {"games": int(len(d))}
    m = d.copy()
    m["kh"], m["ka"] = m.home.map(_n), m.away.map(_n)
    m["date"] = m.start.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d")
    r = results.copy()
    r["kh"], r["ka"] = r.home_name.map(_n), r.away_name.map(_n)
    r["date"] = r["date"].astype(str)
    m = m.merge(r[["date", "kh", "ka", "home_score", "away_score"]], on=["date", "kh", "ka"], how="left")
    # (a) closing line
    c = m.dropna(subset=["pin_close_p", "pin_p", "mkt_p"])
    out["closing_prediction"] = {
        "games": int(len(c)),
        "win_prob_mae_pinnacle_anchor": round(float((c.pin_p - c.pin_close_p).abs().mean()), 4),
        "win_prob_mae_consensus_anchor": round(float((c.mkt_p - c.pin_close_p).abs().mean()), 4)}
    for col, name in (("spread", "spread"), ("total", "total")):
        x = m.dropna(subset=[f"pin_close_{col}", f"pin_{col}", f"mkt_{col}"])
        out["closing_prediction"][f"{name}_mae_pinnacle_anchor"] = round(float((x[f"pin_{col}"] - x[f"pin_close_{col}"]).abs().mean()), 3)
        out["closing_prediction"][f"{name}_mae_consensus_anchor"] = round(float((x[f"mkt_{col}"] - x[f"pin_close_{col}"]).abs().mean()), 3)
    # (b) results
    z = m.dropna(subset=["pin_p", "mkt_p", "home_score", "away_score"])
    z = z[z.home_score != z.away_score]
    y = (z.home_score > z.away_score).astype(float).to_numpy()
    res = {"games": int(len(z))}
    if len(z):
        for name, col in (("pinnacle_anchor", "pin_p"), ("consensus_anchor", "mkt_p"), ("pinnacle_close", "pin_close_p")):
            v = z.dropna(subset=[col]) if col == "pin_close_p" else z
            yy = (v.home_score > v.away_score).astype(float).to_numpy()
            res[f"log_loss_{name}"] = round(_ll(v[col], yy), 4)
            res[f"brier_{name}"] = round(float(np.mean((v[col].to_numpy(float) - yy) ** 2)), 4)
        zs = z.dropna(subset=["pin_spread", "mkt_spread"])
        res["spread_abs_error_pinnacle_anchor"] = round(float(((zs.home_score - zs.away_score) + zs.pin_spread).abs().mean()), 3)
        res["spread_abs_error_consensus_anchor"] = round(float(((zs.home_score - zs.away_score) + zs.mkt_spread).abs().mean()), 3)
        zt = z.dropna(subset=["pin_total", "mkt_total"])
        res["total_abs_error_pinnacle_anchor"] = round(float(((zt.home_score + zt.away_score) - zt.pin_total).abs().mean()), 3)
        res["total_abs_error_consensus_anchor"] = round(float(((zt.home_score + zt.away_score) - zt.mkt_total).abs().mean()), 3)
    out["results"] = res
    cp = out["closing_prediction"]
    wins = [cp["win_prob_mae_pinnacle_anchor"] < cp["win_prob_mae_consensus_anchor"]]
    if res.get("games"):
        wins.append(res["log_loss_pinnacle_anchor"] < res["log_loss_consensus_anchor"])
    out["verdict"] = ("Pinnacle anchor beats the consensus on closing-line error and on results log loss: worth testing as the main anchor"
                      if all(wins) and res.get("games", 0) >= MIN_GAMES else
                      "Not enough evidence that the Pinnacle anchor is better than the consensus yet" if res.get("games", 0) < MIN_GAMES else
                      "Pinnacle anchor does not beat the consensus on both measures; keep the current blend")
    return out


def run(today: dt.date | None = None, write: bool = True, sharp_db: Path = SHARP_DB, lines_db: Path = LINES_DB, results_fn=None) -> dict:
    today = today or dt.date.today()
    n_days, first, n_games = days_with_close(sharp_db, lines_db)
    doc = {"updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "needed_days": MIN_DAYS,
           "days_so_far": n_days, "games_with_close": n_games, "first_snapshot": first}
    if first:
        doc["eligible_on"] = (dt.date.fromisoformat(first) + dt.timedelta(days=MIN_DAYS)).isoformat()
    if n_days < MIN_DAYS:
        doc.update(status="pending", note=(f"Pending: Pinnacle closing lines have been logged for {n_days} of the {MIN_DAYS} game days needed "
                                           "(logging started Dec 14, 2026). The test runs automatically once 14 days exist: "
                                           "Pinnacle's no-vig number vs our current market blend at predicting closing lines and results. No result yet."))
    else:
        d = load(sharp_db, lines_db)
        try:
            if results_fn is None:
                from .model_trials import _results
                results_fn = lambda sports, dates: pd.concat([_results(s, dates) for s in sports], ignore_index=True)
            res = results_fn(sorted(set(d.sport)), sorted(d.start.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d").unique()))
            doc["result"] = evaluate(d, res)
            doc.update(status="tested", note="Tested on genuine pregame anchors (about 3 hours before the start). Small samples early on; this test refreshes daily.")
        except Exception as e:
            doc.update(status="error", note=f"Test could not run this week: {type(e).__name__}")
    if write:
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


REFRESH_HOURS = 3.0
TESTED_REFRESH_HOURS = 24.0


def _parse_time(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def refresh_if_needed(force: bool = False, now: dt.datetime | None = None) -> dict | None:
    """Refresh the saved report from stored lines. Keep the previous report if a runner has less data or the test fails."""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        old = json.loads(OUT.read_text())
    except Exception:
        old = None
    if isinstance(old, dict) and not force:
        updated = _parse_time(old.get("updated_at"))
        hours = TESTED_REFRESH_HOURS if old.get("status") == "tested" else REFRESH_HOURS
        if updated is not None and 0 <= (now - updated).total_seconds() < hours * 3600:
            return old
    try:
        from zoneinfo import ZoneInfo
        today = now.astimezone(ZoneInfo("America/Los_Angeles")).date()
        doc = run(today=today, write=False)
        if isinstance(old, dict):
            lost_data = (int(doc.get("days_so_far") or 0) < int(old.get("days_so_far") or 0) or
                         int(doc.get("games_with_close") or 0) < int(old.get("games_with_close") or 0))
            if lost_data:
                print("Pinnacle test summary: keeping the saved report; this runner has less closing-line history")
                return old
            if doc.get("status") == "error" and old.get("status") == "tested":
                print("Pinnacle test summary: refresh failed; keeping the previous tested report")
                return old
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(OUT)
        return doc
    except Exception as e:
        print(f"Pinnacle test summary refresh failed ({type(e).__name__}); keeping the saved report")
        return old


def feed_block() -> dict | None:
    import os
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return refresh_if_needed()
    try:
        return json.loads(OUT.read_text())
    except Exception:
        try:
            return run(write=False)
        except Exception:
            return None


def publish(repo: Path | str, force: bool = False) -> bool:
    """Keep the published results feed current even when this run did not rebuild all results."""
    path = Path(repo) / "results.json"
    try:
        raw = path.read_text()
        results = json.loads(raw)
    except Exception:
        return False
    # A newer published report must not be replaced by an older local state file.
    published = results.get("pinnacle_anchor")
    try:
        local = json.loads(OUT.read_text())
    except Exception:
        local = None
    if isinstance(published, dict):
        pt = _parse_time(published.get("updated_at"))
        lt = _parse_time(local.get("updated_at")) if isinstance(local, dict) else None
        if pt and (lt is None or pt > lt):
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(published, indent=1) + "\n")
    doc = refresh_if_needed(force=force)
    if not isinstance(doc, dict) or results.get("pinnacle_anchor") == doc:
        return False
    results["pinnacle_anchor"] = doc
    # Preserve the feed's formatting. This section has its own timestamp; leave the whole-feed time alone.
    text = None
    for indent in (2, 1, 4, None):
        for ascii_only in (True, False):
            if json.dumps(json.loads(raw), indent=indent, ensure_ascii=ascii_only) == raw.rstrip("\n"):
                text = json.dumps(results, indent=indent, ensure_ascii=ascii_only) + ("\n" if raw.endswith("\n") else "")
                break
        if text is not None:
            break
    if text is None:
        text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    changed = publish(args.repo, force=args.force)
    print("Pinnacle test summary:", "published results updated" if changed else "published results unchanged")
