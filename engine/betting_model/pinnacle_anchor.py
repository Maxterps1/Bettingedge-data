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


def load(sharp_db: Path = SHARP_DB, lines_db: Path = LINES_DB) -> pd.DataFrame:
    """One row per (sport, home, away, start): Pinnacle anchor and close, consensus anchor, all timestamps."""
    if not Path(sharp_db).exists() or not Path(lines_db).exists():
        return pd.DataFrame()
    s = sqlite3.connect(sharp_db)
    pin = pd.read_sql("SELECT * FROM ref WHERE book='Pinnacle'", s)
    s.close()
    if pin.empty:
        return pd.DataFrame()
    l = sqlite3.connect(lines_db)
    cons = pd.read_sql("SELECT ts, sport, an_id, start_utc, home, away, spread_home, total, p_home FROM cons WHERE start_utc IS NOT NULL", l)
    l.close()
    pin["t"] = pd.to_datetime(pin.ts, utc=True)
    cons["t"] = pd.to_datetime(cons.ts, utc=True)
    cons["start"] = pd.to_datetime(cons.start_utc, utc=True, errors="coerce")
    games = cons.drop_duplicates(["sport", "home", "away", "start"])[["sport", "home", "away", "start", "an_id"]].dropna(subset=["start"])
    pin = pin.drop(columns=["start"]).merge(games, on=["sport", "home", "away"], how="inner")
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
                                           "(logging started Dec 14, 2026). The weekly retune runs this test automatically once 14 days exist: "
                                           "Pinnacle's no-vig number vs our current market blend at predicting closing lines and results. No result yet."))
    else:
        d = load(sharp_db, lines_db)
        try:
            if results_fn is None:
                from .model_trials import _results
                results_fn = lambda sports, dates: pd.concat([_results(s, dates) for s in sports], ignore_index=True)
            res = results_fn(sorted(set(d.sport)), sorted(d.start.dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d").unique()))
            doc["result"] = evaluate(d, res)
            doc.update(status="tested", note="Tested on genuine pregame anchors (about 3 hours before the start). Small samples early on; the weekly retune re-runs it.")
        except Exception as e:
            doc.update(status="error", note=f"Test could not run this week: {type(e).__name__}")
    if write:
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def feed_block() -> dict | None:
    try:
        return json.loads(OUT.read_text())
    except Exception:
        try:
            return run(write=False)
        except Exception:
            return None
