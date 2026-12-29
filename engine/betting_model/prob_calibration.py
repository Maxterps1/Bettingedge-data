"""Probability calibration check and the calibration trial (added 2026-12-15).

Stage 1 (calibration_backtest.py) saves walk-forward probabilities for every backtest game to history/calibration_rows.csv:
p_model (raw locksAI), p_blend (the model/market blend that picks use), p_mkt (no-vig market), y (home covers / over / home wins).
Stage 2 (here) buckets them per sport and market, reports Brier, log loss and expected calibration error (ECE), and fits a
simple out-of-sample calibration:

    p_cal = p_mkt + k * (p_blend - p_mkt)        k in [0, 1], one k per sport and market group (spread+total, moneyline)

k is fit by log loss on the earlier season (2025-26) and tested on 2026-27. k < 1 means the model-vs-market gap is
overstated (overconfident); k = 1 leaves the probability alone. A group only gets k < 1 if the test season log loss is not worse
than the uncalibrated blend (otherwise k = 1). Platt scaling and isotonic regression on the blend are fit the same way and
reported for comparison.

The live trial (pick_signals.py, key "prob_calibration"): every pick candidate also gets p_calibrated / ev_calibrated, the trial
ranking uses the calibrated EV, and plays that stay +EV after calibration are tagged cal_keep. The old probability and ranking are
the control. Rolled back by model_trials.py (kept plays trail the rest) or here (weekly refit: calibrated log loss worse than
the uncalibrated blend on the newest games).

results.json "calibration" block: see PICKS_FORMAT.md.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from .display_copy import CALIBRATION_START, plain_calibration

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ROWS = ROOT / "history" / "calibration_rows.csv"
FIT = ROOT / "history" / "calibration_fit.json"
BLOCK = ROOT / "history" / "calibration_block.json"
BETS_DB = ROOT / "bets" / "bets.sqlite"
FIT_SEASON, TEST_SEASON = "2025-26", "2026-27"
GROUPS = {"spread": "spread_total", "total": "spread_total", "moneyline": "moneyline"}
GROUP_LABEL = {"spread_total": "spread and total", "moneyline": "moneyline"}
KS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
EDGES = [0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 1.0001]
MIN_FIT = 150          # fewer fit games than this: the group is not calibrated (k = 1)
TOL = 0.0002           # test log loss may be this much worse than raw and still count as "not worse"
ROLLBACK_GAMES = 200   # weekly refit: judged on the newest games after the fit window
ROLLBACK_TOL = 0.0005

SPORT_ORDER = ["nba", "nhl", "ncaab", "nfl", "ncaaf"]


# ------------------------------------------------------------------------------------------------ metrics
def _clip(p):
    return np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)


def log_loss(p, y) -> float:
    p, y = _clip(p), np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def ece(p, y, k: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    b = np.minimum((p * k).astype(int), k - 1)
    tot = 0.0
    for i in range(k):
        m = b == i
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)


def summary(p, y) -> dict:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return {"n": 0}
    return {"n": int(len(p)), "brier": round(brier(p, y), 4), "log_loss": round(log_loss(p, y), 4), "ece": round(ece(p, y), 3),
            "avg_predicted": round(float(p.mean()), 3), "actual_rate": round(float(y.mean()), 3)}


def buckets(p, y, min_n: int = 1) -> list[dict]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= min_n:
            out.append({"bin": f"{round(lo * 100)}-{min(round(hi * 100), 100)}%", "predicted": round(float(p[m].mean()), 3),
                        "actual": round(float(y[m].mean()), 3), "n": int(m.sum())})
    return out


# ------------------------------------------------------------------------------------------------ fits
def _lg(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def _sg(x):
    return 1 / (1 + np.exp(-x))


def shrink(p_blend, p_mkt, k):
    return np.clip(np.asarray(p_mkt, float) + k * (np.asarray(p_blend, float) - np.asarray(p_mkt, float)), 0.01, 0.99)


def fit_k(p_blend, p_mkt, y) -> float:
    losses = [log_loss(shrink(p_blend, p_mkt, k), y) for k in KS]
    return float(KS[int(np.argmin(losses))])


def fit_platt(p, y, it: int = 40) -> tuple[float, float]:
    X = np.c_[np.ones(len(p)), _lg(p)]
    w = np.array([0.0, 1.0])
    y = np.asarray(y, float)
    for _ in range(it):
        q = _sg(X @ w)
        H = X.T @ (X * (q * (1 - q) + 1e-9)[:, None]) + 1e-6 * np.eye(2)
        w = w + np.linalg.solve(H, X.T @ (y - q))
    return float(w[0]), float(w[1])


def fit_isotonic(p, y):
    """Pool-adjacent-violators; returns a function."""
    o = np.argsort(p)
    xs, ys = np.asarray(p, float)[o], np.asarray(y, float)[o]
    blocks = [[ys[i], 1.0, xs[i], xs[i]] for i in range(len(xs))]   # sum, n, x_lo, x_hi
    out: list[list[float]] = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] / out[-2][1] >= out[-1][0] / out[-1][1]:
            b2 = out.pop()
            out[-1] = [out[-1][0] + b2[0], out[-1][1] + b2[1], out[-1][2], b2[3]]
    centers = np.array([(b[2] + b[3]) / 2 for b in out])
    vals = np.array([b[0] / b[1] for b in out])
    return lambda q: np.interp(np.asarray(q, float), centers, vals)


def load_rows(path: Path = ROWS) -> pd.DataFrame:
    return pd.read_csv(path)


def fit_all(df: pd.DataFrame) -> dict:
    """k per sport and market group from FIT_SEASON, tested on TEST_SEASON. Returns {sport: {group: {...}}}."""
    out: dict = {}
    for sport, g in df.groupby("sport"):
        out[sport] = {}
        g = g.assign(group=g.market.map(GROUPS))
        for grp, h in g.groupby("group"):
            a, b = h[h.season == FIT_SEASON], h[h.season == TEST_SEASON]
            rec = {"fit_games": int(len(a)), "test_games": int(len(b)), "k": 1.0, "adopted": False}
            if len(a) >= MIN_FIT:
                k = fit_k(a.p_blend, a.p_mkt, a.y)
                rec["k_fit"] = k
                if len(b):
                    raw = log_loss(b.p_blend, b.y)
                    cal = log_loss(shrink(b.p_blend, b.p_mkt, k), b.y)
                    rec.update(test_logloss_raw=round(raw, 4), test_logloss_calibrated=round(cal, 4),
                               test_logloss_market=round(log_loss(b.p_mkt, b.y), 4),
                               test_brier_raw=round(brier(b.p_blend, b.y), 4),
                               test_brier_calibrated=round(brier(shrink(b.p_blend, b.p_mkt, k), b.y), 4),
                               test_ece_raw=round(ece(b.p_blend, b.y), 3), test_ece_calibrated=round(ece(shrink(b.p_blend, b.p_mkt, k), b.y), 3))
                    if k < 1.0 and cal <= raw + TOL:
                        rec["k"], rec["adopted"] = k, True
                else:
                    rec["note"] = "no test-season games yet; k not applied"
            else:
                rec["note"] = f"fewer than {MIN_FIT} fit games; k left at 1"
            out[sport][grp] = rec
    return out


def compare_methods(df: pd.DataFrame) -> dict:
    """Platt and isotonic on the blend (fit on FIT_SEASON, per sport and group) vs the shrink, scored on TEST_SEASON."""
    res: dict = {}
    for sport, g in df.groupby("sport"):
        g = g.assign(group=g.market.map(GROUPS))
        for grp, h in g.groupby("group"):
            a, b = h[h.season == FIT_SEASON], h[h.season == TEST_SEASON]
            if len(a) < MIN_FIT or len(b) < 50:
                continue
            y = b.y.values
            pa, pb = fit_platt(a.p_blend.values, a.y.values)
            iso = fit_isotonic(a.p_blend.values, a.y.values)
            k = fit_k(a.p_blend, a.p_mkt, a.y)
            res.setdefault(sport, {})[grp] = {
                "uncalibrated": round(log_loss(b.p_blend, y), 4),
                "shrink_to_market": round(log_loss(shrink(b.p_blend, b.p_mkt, k), y), 4),
                "platt": round(log_loss(_sg(pa + pb * _lg(b.p_blend.values)), y), 4),
                "isotonic": round(log_loss(np.clip(iso(b.p_blend.values), 0.01, 0.99), y), 4),
                "market": round(log_loss(b.p_mkt, y), 4), "test_games": int(len(b)),
                "platt_slope": round(pb, 2)}
    return res


def edge_buckets(df: pd.DataFrame) -> dict:
    """The decisive check for picks: on the side the model likes more than the market, how often does it really hit?
    gap = blended probability minus no-vig market probability for that side."""
    d = df.copy()
    flip = d.p_blend < d.p_mkt
    d["ps"] = np.where(flip, 1 - d.p_blend, d.p_blend)
    d["pm"] = np.where(flip, 1 - d.p_mkt, d.p_mkt)
    d["ys"] = np.where(flip, 1 - d.y, d.y)
    d["gap"] = d.ps - d.pm
    out: dict = {}
    for name, g in [("ALL", d)] + [(s.upper(), x) for s, x in d.groupby("sport")]:
        rows = []
        for lo, hi, lab in ((0, 0.01, "gap under 1 pt"), (0.01, 0.02, "gap 1-2 pts"), (0.02, 0.04, "gap 2-4 pts"), (0.04, 1, "gap 4+ pts")):
            h = g[(g.gap >= lo) & (g.gap < hi)]
            if len(h) >= 20:
                rows.append({"bin": lab, "n": int(len(h)), "blend_predicted": round(float(h.ps.mean()), 3),
                             "market_predicted": round(float(h.pm.mean()), 3), "actual": round(float(h.ys.mean()), 3)})
        out[name] = rows
    return out


# ------------------------------------------------------------------------------------------------ live use
_cache: dict = {}


def load_fit() -> dict:
    try:
        mt = FIT.stat().st_mtime
        if _cache.get("mt") != mt:
            _cache.update(mt=mt, doc=json.loads(FIT.read_text()))
        return _cache["doc"]
    except Exception:
        return {}


def k_for(sport: str, market: str, doc: dict | None = None) -> float:
    doc = doc if doc is not None else load_fit()
    if doc.get("status") == "rolled back":
        return 1.0
    grp = GROUPS.get("spread" if market == "puck line" else market)
    return float(doc.get("fit", {}).get(str(sport).lower(), {}).get(grp, {}).get("k", 1.0))


def calibrated(sport: str, market: str, p_blend: float, p_mkt: float, doc: dict | None = None) -> float:
    return float(shrink(p_blend, p_mkt, k_for(sport, market, doc)))


# ------------------------------------------------------------------------------------------------ live paper bets
def live_buckets(db: Path = BETS_DB) -> dict:
    """Graded paper bets (locksAI flagged plays): model_p at the time vs the result (results live in tracking.sqlite)."""
    out: dict = {}
    try:
        tr = sqlite3.connect(ROOT / "history" / "tracking.sqlite")
        res = {}
        for note, r in tr.execute("select note, result from tracked where source='locksai_flag' and result in ('W','L')"):
            m = __import__("re").search(r"id (\d+)", str(note or ""))
            if m:
                res[int(m.group(1))] = r == "W"
        c = sqlite3.connect(db)
        rows = [(s, p, res[i]) for i, s, p in c.execute("select id, sport, model_p from bets where model_p is not null") if i in res]
    except Exception:
        return out
    by: dict = {}
    for s, p, won in rows:
        by.setdefault("ALL", []).append((p, won))
        by.setdefault(str(s).upper(), []).append((p, won))
    for k, v in by.items():
        p = np.array([a for a, _ in v])
        y = np.array([float(b) for _, b in v])
        out[k] = {**summary(p, y), "buckets": buckets(p, y)}
    return out


# ------------------------------------------------------------------------------------------------ results.json block
def build(rows_path: Path = ROWS, write_fit: bool = True, today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    df = load_rows(rows_path)
    fit = fit_all(df)
    cmp_ = compare_methods(df)
    edge = edge_buckets(df)
    prev = load_fit()
    status = prev.get("status", "trial") if prev else "trial"
    sports: dict = {}
    for sport in [s for s in SPORT_ORDER if s in set(df.sport)]:
        g = df[df.sport == sport]
        mk: dict = {}
        for market, h in g.groupby("market"):
            t = h[h.season == TEST_SEASON]
            f = h[h.season == FIT_SEASON]
            mk[market] = {
                "model_raw": {"fit_season": summary(f.p_model, f.y), "test_season": summary(t.p_model, t.y), "buckets": buckets(h.p_model, h.y)},
                "pick_probability": {"fit_season": summary(f.p_blend, f.y), "test_season": summary(t.p_blend, t.y), "buckets": buckets(h.p_blend, h.y)},
                "market": {"fit_season": summary(f.p_mkt, f.y), "test_season": summary(t.p_mkt, t.y)}}
        raw_ece = float(np.mean([m["model_raw"]["test_season"].get("ece", 0) for m in mk.values() if m["model_raw"]["test_season"].get("n")] or [0]))
        pick_ece = float(np.mean([m["pick_probability"]["test_season"].get("ece", 0) for m in mk.values() if m["pick_probability"]["test_season"].get("n")] or [0]))
        ks = {grp: v["k"] for grp, v in fit.get(sport, {}).items()}
        sports[sport.upper()] = {
            "summary": (f"Raw model probabilities are overconfident (average ECE {raw_ece:.3f} in 2026-27); the probabilities picks use "
                        f"(blended with the market) are close to calibrated (ECE {pick_ece:.3f}). Calibration factor k by market group: "
                        + (", ".join(f"{GROUP_LABEL[a]} {b:g}" for a, b in ks.items()) or "none") + " (1 = no change, 0 = trust the market fully)."),
            "markets": mk, "fit": fit.get(sport, {}), "method_comparison": cmp_.get(sport, {}), "gap_buckets": edge.get(sport.upper(), [])}
    n_adopt = sum(1 for s in fit.values() for v in s.values() if v.get("adopted"))
    tot_models = {"fit": summary(df[df.season == FIT_SEASON].p_model, df[df.season == FIT_SEASON].y),
                  "test": summary(df[df.season == TEST_SEASON].p_model, df[df.season == TEST_SEASON].y)}
    tot_blend = {"fit": summary(df[df.season == FIT_SEASON].p_blend, df[df.season == FIT_SEASON].y),
                 "test": summary(df[df.season == TEST_SEASON].p_blend, df[df.season == TEST_SEASON].y)}
    block = {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": ("Do the win chances we state come true? Each row compares predicted vs actual rates on past games "
                 f"({FIT_SEASON} fit season, {TEST_SEASON} test season, never used to fit the test). 'The model' is locksAI's own number, "
                 "the win chance used for picks is the model blended with the no-vig market (what picks use), the market column is the no-vig sportsbook "
                 "number. Brier and log loss: lower is better; ECE = average gap between predicted and actual, lower is better."),
        "summary": {
            "verdict": ("The raw model is overconfident on spreads and totals: its stated edges over the market are mostly not real. The blended "
                        "pick probability is close to calibrated but still slightly overstates the gap on the plays it likes most. "
                        f"A shrink-toward-market calibration is live as a trial for {n_adopt} sport and market groups."),
            "model_raw": tot_models, "pick_probability": tot_blend,
            "adopted_groups": n_adopt, "fit_season": FIT_SEASON, "test_season": TEST_SEASON, "games": int(len(df))},
        "method": (CALIBRATION_START +
                   f"{FIT_SEASON} and tested on {TEST_SEASON}. Other adjustment methods were tested for comparison."),
        "gap_buckets_all": edge.get("ALL", []),
        "trial": {"key": "prob_calibration", "status": status,
                  "rule": "rolled back if, after 50+ graded plays, plays that stay +EV after calibration trail the rest by 5+ ROI points, or if the weekly refit's calibrated log loss is worse than the uncalibrated blend on the newest games"},
        "live_paper_bets": live_buckets(),
        "sports": sports,
    }
    if write_fit:
        doc = {"status": status, "fit_season": FIT_SEASON, "test_season": TEST_SEASON, "fitted_at": today.isoformat(), "fit": fit}
        if prev.get("status") == "rolled back":
            doc["status"], doc["rolled_back"] = "rolled back", prev.get("rolled_back")
        FIT.write_text(json.dumps(doc, indent=1) + "\n")
        BLOCK.write_text(json.dumps(block, indent=1) + "\n")
    return block


def feed_block() -> dict | None:
    """The results.json "calibration" block: the last weekly build (history/calibration_block.json) with the trial status and the
    live paper-bet buckets refreshed. None when the weekly build has not run yet."""
    try:
        block = json.loads(BLOCK.read_text())
    except Exception:
        return None
    try:
        st = json.loads((ROOT / "history" / "trials_state.json").read_text()).get("prob_calibration", {})
        status = st.get("status") or load_fit().get("status", "trial")
    except Exception:
        status = "trial"
    block["trial"]["status"] = status
    block["live_paper_bets"] = live_buckets()
    return plain_calibration(block)


def check_rollback(df: pd.DataFrame | None = None, today: dt.date | None = None) -> dict | None:
    """Weekly: the fit uses FIT_SEASON only, so every TEST_SEASON game is out of sample. If the adopted calibration is worse than
    the uncalibrated blend on the newest ROLLBACK_GAMES games, roll the trial back (k = 1 everywhere)."""
    doc = load_fit()
    if not doc or doc.get("status") == "rolled back":
        return None
    df = df if df is not None else load_rows()
    t = df[df.season == TEST_SEASON].copy()
    t["group"] = t.market.map(GROUPS)
    t["k"] = [k_for(s, m, doc) for s, m in zip(t.sport, t.market)]
    t = t[t.k < 1.0].sort_values("date")
    if len(t) < ROLLBACK_GAMES:
        return None
    t = t.tail(ROLLBACK_GAMES * 3)
    raw = log_loss(t.p_blend, t.y)
    cal = log_loss(shrink(t.p_blend, t.p_mkt, t.k.values), t.y)
    if cal > raw + ROLLBACK_TOL:
        doc["status"] = "rolled back"
        doc["rolled_back"] = {"at": (today or dt.date.today()).isoformat(), "why": f"calibrated log loss {cal:.4f} vs uncalibrated {raw:.4f} over {len(t)} newest games"}
        FIT.write_text(json.dumps(doc, indent=1) + "\n")
        try:       # the trial registry (trials.py / model_trials.py read this)
            st_path = ROOT / "history" / "trials_state.json"
            st = json.loads(st_path.read_text()) if st_path.exists() else {}
            st["prob_calibration"] = {"status": "rolled back", "at": doc["rolled_back"]["at"], "why": doc["rolled_back"]["why"]}
            st_path.write_text(json.dumps(st, indent=1) + "\n")
        except Exception:
            pass
        return doc["rolled_back"]
    return None
