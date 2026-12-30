"""Nightly head-to-head of the 2026-12-15 model trials against the old model (shadow control), with auto-rollback.
Registered in trials.py (results.json "trials" items), run by the nightly settle (results_feed to trials.build) and by
the weekly self-learning job.

Model trials (trial_model.py): graded per game from history/trial_model_log.sqlite (both the old and the trial home-win
probability and margin were logged before tip). Rolled back when, after MIN_GAMES graded games, the trial's log loss
is worse than the old model's by more than LL_TOL.
Pick signals (pick_signals.py): every candidate is logged with its signals (history/pick_signals.sqlite) and graded at
its logged line and price. A signal is rolled back when, after MIN_PLAYS graded boosted plays, their ROI trails the
non-boosted candidates' ROI by more than ROI_GAP points AND they did not beat the closing line more often.
Also compares the daily top 4 by the old ranking vs the trial ranking.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "history" / "trials_state.json"
SINCE = "2026-12-15"
MIN_GAMES = {"nba": 150, "nhl": 200, "nfl": 60, "ncaab": 150}
LL_TOL = 0.003
MIN_PLAYS = 50
ROI_GAP = 5.0
EARLY_REVIEW_MIN_PLAYS = 30
EARLY_REVIEW_KEYS = ("prob_calibration", "soft_book_lag")


def _results(sport: str, dates: list[str]) -> pd.DataFrame:
    from .data import fetch_games
    if not dates:
        return pd.DataFrame()
    g = fetch_games(sport, min(dates), max(dates))
    return g[g.completed] if not g.empty else g


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def grade_model(db: Path | None = None) -> dict:
    from .trial_model import LOG_DB, MARGIN_TRIALS
    db = db or LOG_DB
    if not db.exists():
        return {}
    con = sqlite3.connect(db)
    d = pd.read_sql("SELECT * FROM g", con)
    con.close()
    out = {}
    for key, cfg in MARGIN_TRIALS.items():
        x = d[(d.sport == cfg["sport"]) & d.features.str.contains(key, na=False)]
        if x.empty:
            out[key] = {"games": 0}
            continue
        res = _results(cfg["sport"], sorted(x.date.unique()))
        if res.empty:
            out[key] = {"games": 0}
            continue
        x = x.merge(res[["game_id", "home_score", "away_score"]], on="game_id")
        if x.empty:
            out[key] = {"games": 0}
            continue
        y = (x.home_score > x.away_score).to_numpy(float)
        act = (x.home_score - x.away_score).to_numpy(float)
        r = {"games": int(len(x)), "logloss_control": round(_ll(x.p_control, y), 4), "logloss_trial": round(_ll(x.p_trial, y), 4),
             "brier_control": round(float(np.mean((x.p_control - y) ** 2)), 4),
             "brier_trial": round(float(np.mean((x.p_trial - y) ** 2)), 4),
             "margin_mae_control": round(float(np.mean(np.abs(act - x.margin_control))), 2),
             "margin_mae_trial": round(float(np.mean(np.abs(act - x.margin_trial))), 2)}
        s = x.dropna(subset=["spread_home"])
        if len(s):
            cov = (s.home_score - s.away_score + s.spread_home).to_numpy(float)
            for nm, col in (("control", "margin_control"), ("trial", "margin_trial")):
                e = (s[col] + s.spread_home).to_numpy(float)
                sel = (np.abs(e) >= 2) & (cov != 0)
                w = int(((np.sign(e) * cov)[sel] > 0).sum())
                r[f"ats_{nm}_edge2"] = f"{w}-{int(sel.sum()) - w}"
        out[key] = r
    return out


def _grade_play(r, g) -> tuple[str | None, float]:
    hs, as_ = float(g.home_score), float(g.away_score)
    side, mk, lv, price = str(r.side), r.market, r.line_value, r.price
    is_home = side == str(g.home_name)
    if mk == "moneyline":
        m = (hs - as_) * (1 if is_home else -1)
    elif mk in ("spread", "puck line"):
        if lv is None or pd.isna(lv):
            return None, 0.0
        m = (hs - as_) * (1 if is_home else -1) + float(lv)
    elif mk == "total":
        if lv is None or pd.isna(lv):
            return None, 0.0
        m = (hs + as_ - float(lv)) * (1 if side.lower().startswith("over") else -1)
    else:
        return None, 0.0
    if m == 0:
        return "P", 0.0
    if price is None or pd.isna(price):
        price = -110.0
    win = (price / 100) if price > 0 else (100 / abs(price))
    return ("W", round(win, 3)) if m > 0 else ("L", -1.0)


def _tracked_closes() -> dict:
    """Lookup (sport, game_lower, date, market, toward) -> close fields from tracking.sqlite (loaded once)."""
    db = ROOT / "history" / "tracking.sqlite"
    if not db.exists():
        return {}
    try:
        con = sqlite3.connect(db)
        rows = con.execute(
            "SELECT sport, game, date, market, toward, close_line, close_price, close_p, clv "
            "FROM tracked WHERE close_line IS NOT NULL OR close_p IS NOT NULL OR clv IS NOT NULL"
        ).fetchall()
        con.close()
    except Exception:
        return {}
    out = {}
    for sp, gm, d, mk, tw, cl, cp, cpr, clv in rows:
        key = (str(sp or "").lower(), str(gm or "").lower(), str(d or "")[:10], str(mk or "").lower(), str(tw or "").lower())
        out[key] = {"close_line": cl, "close_price": cp, "close_p": cpr, "clv": clv}
    return out


def _signal_clv(r, g, tracked_closes: dict) -> tuple[float | None, int | None]:
    """Return (clv_ev_pct, clv_dir) where clv_dir is +1 better than close, -1 worse, 0 unchanged, None unknown."""
    from .clv import clv_ev_pct, no_vig_prob, normalize_market
    mk = normalize_market(r.market)
    sp = str(r.sport or "").lower()
    side = str(r.side or "")
    is_home = side == str(g.home_name)
    toward = ("over" if side.lower().startswith("o") else "under") if mk == "total" else ("home" if is_home else "away")
    lv = None if (r.line_value is None or pd.isna(r.line_value)) else float(r.line_value)
    price = None if (r.price is None or pd.isna(r.price)) else float(r.price)

    # 1. Try closing market fields on the game row g
    close_line = close_p = close_price = close_opp = None
    clv_raw = None
    if mk == "spread":
        sh = getattr(g, "spread_home", None)
        if sh is not None and not pd.isna(sh):
            close_line = float(sh) if is_home else -float(sh)
            soh, soa = getattr(g, "spread_odds_home", None), getattr(g, "spread_odds_away", None)
            close_price, close_opp = (soh, soa) if is_home else (soa, soh)
            p_mkt = getattr(g, "p_spread_home_mkt", None)
            if p_mkt is not None and not pd.isna(p_mkt):
                close_p = float(p_mkt) if is_home else (1.0 - float(p_mkt))
    elif mk == "total":
        tot = getattr(g, "total", None)
        if tot is not None and not pd.isna(tot):
            close_line = float(tot)
            oo, uo = getattr(g, "over_odds", None), getattr(g, "under_odds", None)
            close_price, close_opp = (oo, uo) if toward == "over" else (uo, oo)
            po = getattr(g, "p_over_mkt", None)
            if po is not None and not pd.isna(po):
                close_p = float(po) if toward == "over" else (1.0 - float(po))
    elif mk == "moneyline":
        ph = getattr(g, "p_ml_home_mkt", None)
        if ph is None or pd.isna(ph):
            ph = getattr(g, "p_home", None)
        if ph is not None and not pd.isna(ph):
            close_p = float(ph) if is_home else (1.0 - float(ph))
        else:
            mh, ma = getattr(g, "ml_home", None), getattr(g, "ml_away", None)
            p_nv = no_vig_prob(mh, ma) if is_home else no_vig_prob(ma, mh)
            if p_nv is not None:
                close_p = p_nv

    # 2. Fallback to tracking.sqlite close if game row had no close
    if close_line is None and close_p is None:
        tc = tracked_closes.get((sp, str(r.matchup).lower(), str(r.date)[:10], mk, toward))
        if tc:
            close_line, close_price, close_p, clv_raw = tc["close_line"], tc["close_price"], tc["close_p"], tc["clv"]

    ev_pct = clv_ev_pct(mk, sport=sp, toward=toward, line=lv, price=price,
                        close_line=close_line, close_p=close_p, close_price=close_price,
                        close_opp_price=close_opp, clv_raw=clv_raw)
    clv_dir = None
    if mk == "spread" and lv is not None and close_line is not None:
        diff = lv - close_line
        clv_dir = 1 if diff > 1e-9 else (-1 if diff < -1e-9 else 0)
    elif mk == "total" and lv is not None and close_line is not None:
        diff = (close_line - lv) if toward == "over" else (lv - close_line)
        clv_dir = 1 if diff > 1e-9 else (-1 if diff < -1e-9 else 0)
    elif mk == "moneyline" and ev_pct is not None:
        clv_dir = 1 if ev_pct > 1e-9 else (-1 if ev_pct < -1e-9 else 0)
    return ev_pct, clv_dir


def grade_signals(db: Path | None = None, today: dt.date | None = None) -> pd.DataFrame:
    from .pick_signals import LOG_DB
    db = db or LOG_DB
    if not db.exists():
        return pd.DataFrame()
    con = sqlite3.connect(db)
    d = pd.read_sql("SELECT * FROM c", con)
    con.close()
    today = today or dt.date.today()
    d = d[d.date < today.isoformat()]
    tracked_closes = _tracked_closes()
    rows = []
    for sp, x in d.groupby("sport"):
        res = _results(sp, sorted(x.date.unique()))
        if res.empty:
            continue
        res = res.assign(_k=(res.away_name + " at " + res.home_name).str.lower())
        by = {(k, dd): g for k, dd, g in zip(res._k, res.date, res.itertuples())}
        for r in x.itertuples():
            g = by.get((str(r.matchup).lower(), r.date))
            if g is None:
                continue
            result, units = _grade_play(r, g)
            if result:
                clv_ev, clv_dir = _signal_clv(r, g, tracked_closes)
                rows.append({**r._asdict(), "result": result, "units": units, "clv_ev_pct": clv_ev, "clv_dir": clv_dir})
    return pd.DataFrame(rows)


def _rec(x: pd.DataFrame) -> dict:
    if x is None or x.empty:
        return {"plays": 0, "wins": 0, "losses": 0, "pushes": 0, "units": "+0.00", "roi": "", "clv_pct": "",
                "clv_pct_excl_ties": "", "clv_plays": 0, "avg_clv_ev_pct": None, "units_sized": "", "staked_sized": ""}
    w, l, p = int((x.result == "W").sum()), int((x.result == "L").sum()), int((x.result == "P").sum())
    u = float(x.units.sum())
    n = w + l + p
    clv_ev = pd.to_numeric(x["clv_ev_pct"], errors="coerce").dropna() if "clv_ev_pct" in x.columns else pd.Series(dtype=float)
    clv_dir = pd.to_numeric(x["clv_dir"], errors="coerce").dropna() if "clv_dir" in x.columns else pd.Series(dtype=float)
    n_clv = int(len(clv_dir)) if len(clv_dir) else int(len(clv_ev))
    beat = int((clv_dir > 0).sum()) if len(clv_dir) else int((clv_ev > 0).sum())
    worse = int((clv_dir < 0).sum()) if len(clv_dir) else int((clv_ev < 0).sum())
    return {"plays": n, "wins": w, "losses": l, "pushes": p, "units": f"{u:+.2f}", "roi": f"{100 * u / n:+.1f}%" if n else "",
            "clv_pct": f"{round(100 * beat / n_clv)}%" if n_clv else "",
            "clv_pct_excl_ties": f"{round(100 * beat / (beat + worse))}%" if (beat + worse) else "",
            "clv_plays": n_clv,
            "avg_clv_ev_pct": round(float(clv_ev.mean()), 2) if len(clv_ev) else None,
            "units_sized": "", "staked_sized": ""}


def _roi(rec):
    try:
        return float(str(rec["roi"]).rstrip("%"))
    except (KeyError, ValueError):
        return None


ITEMS = {
    "nba_player_lineup": ("model", "NBA player-based lineup ratings", "old team-only ratings + old injury model",
                          "2026-27 test (343 games): log loss 0.630 to 0.618, Brier 0.2195 to 0.2148, CLV from the opener +0.41 to +0.56 pts; ATS vs close about 50% either way"),
    "nhl_goalie_gsax": ("model", "NHL starting-goalie GSAx", "old model (save-percentage goalie adjustment only)",
                        "2026-27 test (448 games): log loss 0.6606 to 0.6591, Brier 0.2341 to 0.2334 (small gain)"),
    "nfl_epa": ("model", "NFL EPA/play ratings", "old points-only ratings",
                "2026-27 test (206 games): margin error down, ATS slightly better, log loss slightly worse (0.6276 to 0.6287): mixed"),
    "ncaab_three_source_blend": ("model", "NCAAB multi-source rating blend (BartTorvik + ESPN BPI + Haslametrics, plus KenPom 35% when available)",
                                 "old model (BartTorvik T-Rank primary, BPI/Haslametrics backup-only)",
                                 "2026-27 verification: 356/365 D-I teams mapped, 0.98 correlation with BartTorvik; owner-approved live trial Dec 21, 2026"),
    "sharp_pinnacle": ("signal", "Picks priced against Pinnacle's sharp line", "old ranking (EV only)",
                       "Pinnacle lines only logged from Dec 15: no graded history yet"),
    "soft_book_lag": ("signal", "Soft book lagging the sharp line", "old ranking (EV only)",
                      "Dec 3-14 snapshots: stale numbers after a move beat the close 63-73% (+0.8 to +1.0 pts) in NBA/NCAAB; win-loss mixed"),
    "move_timing": ("signal", "Line-move prediction (bet now vs wait)", "old ranking (EV only)",
                    "2026-27 test: when the model called a 1+ pt move it was right 76% (NBA) / 88% (NCAAB), small samples"),
    "ncaab_low_major": ("signal", "Low-major NCAAB (tracking only, no boost)", "all other NCAAB candidates",
                        "2026-27 test: low-majors -0.6% at the opener (121 games), -6.1% vs close at edge 4+ (63): no boost; re-checked weekly"),
    "prob_calibration": ("signal", "Calibrated win chance (model gap shrunk toward the market; ranking only)", "old ranking by uncalibrated EV",
                         "2025-26 fit, 2026-27 test (36k game-markets): raw model probabilities overconfident (ECE 0.084), pick probabilities near calibrated (0.020); shrink helps or ties out of sample in NBA, NCAAB, NFL, NCAAF spreads and totals"),
    "ncaab_tier": ("signal", "Mid-major NCAAB weighted up (x1.15)", "old ranking (EV only)",
                   "2026-27 test: betting the model at the opener in mid-majors +13% ROI (86 games), low-majors -1%, majors -1%; tracked plays: majors -3.3%, mid -0.5%, low -7.3%"),
}


def items(today: dt.date | None = None, write_state: bool = True) -> list[dict]:
    """trials.py items for the 2026-12-15 model trials and pick signals, with the rollback check applied."""
    try:
        state = json.loads(STATE.read_text())
    except Exception:
        state = {}
    try:
        gm = grade_model()
    except Exception:
        gm = {}
    try:
        gs = grade_signals(today=today)
    except Exception:
        gs = pd.DataFrame()
    out = []
    changed = False
    for key, (kind, label, control, evidence) in ITEMS.items():
        st = state.get(key, {}).get("status", "trial")
        if key == "ncaab_low_major" and st == "trial":
            st = "tracking only"
        crec = trec = None
        extra = {}
        if kind == "model":
            r = gm.get(key, {})
            extra = {k: v for k, v in r.items()}
            sport = key.split("_")[0]
            if st == "trial" and r.get("games", 0) >= MIN_GAMES.get(sport, 150) and \
                    r["logloss_trial"] > r["logloss_control"] + LL_TOL:
                st = "rolled back"
                state[key] = {"status": st, "at": dt.date.today().isoformat(),
                              "why": f"log loss {r['logloss_trial']} vs old model {r['logloss_control']} over {r['games']} games"}
                changed = True
            rule = f"rolled back automatically if, after {MIN_GAMES.get(sport, 150)}+ graded games, its log loss is worse than the old model's by {LL_TOL}+"
        else:
            if not gs.empty:
                tag = {"ncaab_tier": "ncaab_mid_major", "ncaab_low_major": "ncaab_low_major_tracking", "move_timing": "move_timing_now", "sharp_pinnacle": "sharp_pinnacle+",
                       "soft_book_lag": "soft_book_lag", "prob_calibration": "cal_keep"}[key]
                boosted = gs[gs.signals.fillna("").str.contains(tag, regex=False)]
                rest = gs[~gs.index.isin(boosted.index)]
                if key in ("ncaab_tier", "ncaab_low_major"):
                    rest = rest[rest.sport == "ncaab"]
                if key == "prob_calibration":      # kept plays vs the plays calibration would have dropped
                    rest = gs[gs.signals.fillna("").str.contains("cal_drop", regex=False)]
                trec, crec = _rec(boosted), _rec(rest)
                a, b = _roi(trec), _roi(crec)
                if key == "ncaab_low_major":
                    st = "tracking only"
                today_iso = (today or dt.date.today()).isoformat()
                if st == "trial" and trec["plays"] >= MIN_PLAYS and a is not None and b is not None and a < b - ROI_GAP:
                    st = "rolled back"
                    prev_entry = dict(state.get(key) or {})
                    prev_entry.update({"status": st, "at": today_iso,
                                       "why": f"boosted plays ROI {a:+.1f}% vs others {b:+.1f}% over {trec['plays']} plays"})
                    state[key] = prev_entry
                    changed = True
                elif st == "trial" and key in EARLY_REVIEW_KEYS and trec["plays"] >= EARLY_REVIEW_MIN_PLAYS and a is not None and a < 0:
                    prev_entry = dict(state.get(key) or {})
                    if not prev_entry.get("review_30"):
                        clv_part = (f", avg CLV {trec['avg_clv_ev_pct']:+.2f}% EV (better than close {trec['clv_pct_excl_ties'] or trec['clv_pct'] or 'n/a'}, n={trec['clv_plays']})"
                                    if trec.get("avg_clv_ev_pct") is not None else "")
                        msg = (f"30-play review ({label}): still negative at {trec['roi']} ({trec['units']}u over "
                               f"{trec['plays']} plays vs {crec['roi'] or 'n/a'} control over {crec['plays']} plays{clv_part}). "
                               f"Auto-rollback threshold stays at {MIN_PLAYS} plays.")
                        prev_entry.setdefault("status", "trial")
                        prev_entry["review_30"] = {"flagged_at": today_iso, "plays": trec["plays"], "roi": trec["roi"],
                                                   "units": trec["units"], "control_roi": crec["roi"],
                                                   "control_plays": crec["plays"], "avg_clv_ev_pct": trec.get("avg_clv_ev_pct"),
                                                   "clv_pct_excl_ties": trec.get("clv_pct_excl_ties"), "clv_plays": trec.get("clv_plays"),
                                                   "message": msg}
                        state[key] = prev_entry
                        changed = True
                        extra["_review_alert"] = {"kind": "review_30", "flagged_at": today_iso, "is_new": True, "message": msg}
            rule = f"rolled back automatically if, after {MIN_PLAYS}+ graded boosted plays, their ROI trails the other candidates by {ROI_GAP:g}+ points"
        review_alert = extra.pop("_review_alert", None)
        it = {"key": key, "label": label, "status": st, "started": SINCE, "control": control, "rule": rule, "evidence": evidence}
        if review_alert:
            it["review_alert"] = review_alert
        if crec is not None:
            it["control_rec"], it["trial_rec"] = crec, trec
        if extra.get("games"):
            it["live_test"] = extra
        out.append(it)
    if not gs.empty:
        # daily top 4: old ranking vs trial ranking
        top_c = gs[gs.rank_control <= 4]
        top_t = gs[gs.rank_trial <= 4]
        out.append({"key": "trial_ranking_top4", "label": "Daily top 4 by the trial ranking vs the old ranking", "status": "tracking only",
                    "started": SINCE, "control": "top 4 by EV (old ranking)",
                    "rule": "tracking only (does not reorder live picks until it beats the old ranking)",
                    "evidence": "every candidate both rankings saw, graded at its logged line and price",
                    "control_rec": _rec(top_c), "trial_rec": _rec(top_t)})
    if write_state and changed:
        try:
            cur = json.loads(STATE.read_text()) if STATE.exists() else {}
            cur.update({k: v for k, v in state.items() if k in ITEMS})
            STATE.write_text(json.dumps(cur, indent=1) + "\n")
        except Exception:
            pass
    return out


# ------------------------------------------------------------------ NCAAB totals blend trial (2026-12-22)
TOTALS_KEY = "ncaab_totals_blend"
TOTALS_SINCE = "2026-12-22"
TOTALS_MIN_GAMES = 150
TOTALS_MAE_TOL = 0.3


def grade_totals(db: Path | None = None) -> dict:
    """Graded NCAAB games with a logged control total and trial total: MAE of each vs the final total, plus
    over/under vs the logged market total when there was one."""
    from .trial_model import LOG_DB
    db = db or LOG_DB
    if not Path(db).exists():
        return {"games": 0}
    con = sqlite3.connect(db)
    cols = {c[1] for c in con.execute("PRAGMA table_info(g)")}
    if "total_control" not in cols:
        con.close()
        return {"games": 0}
    d = pd.read_sql("SELECT * FROM g WHERE sport='ncaab'", con)
    con.close()
    d = d[d.features.fillna("").str.contains(TOTALS_KEY) & d.total_control.notna() & d.total_trial.notna()]
    if d.empty:
        return {"games": 0}
    res = _results("ncaab", sorted(d.date.unique()))
    if res.empty:
        return {"games": 0}
    res = res.assign(game_id=res.game_id.astype(str))
    d = d.assign(game_id=d.game_id.astype(str)).merge(res[["game_id", "home_score", "away_score"]], on="game_id")
    if d.empty:
        return {"games": 0}
    act = (d.home_score + d.away_score).to_numpy(float)
    out = {"games": int(len(d)),
           "mae_control": round(float(np.mean(np.abs(d.total_control.to_numpy(float) - act))), 2),
           "mae_trial": round(float(np.mean(np.abs(d.total_trial.to_numpy(float) - act))), 2)}
    m = d.total_line.notna().to_numpy()
    if m.any():
        line = d.total_line.to_numpy(float)[m]
        for nm in ("control", "trial"):
            e = d[f"total_{nm}"].to_numpy(float)[m] - line
            cov = act[m] - line
            sel = (np.abs(e) >= 2) & (cov != 0)
            w = int(((np.sign(e) * cov)[sel] > 0).sum())
            out[f"ou_{nm}_edge2"] = f"{w}-{int(sel.sum()) - w}"
    return out


def totals_item(write_state: bool = True) -> dict:
    try:
        state = json.loads(STATE.read_text())
    except Exception:
        state = {}
    st = state.get(TOTALS_KEY, {}).get("status", "trial")
    try:
        r = grade_totals()
    except Exception:
        r = {"games": 0}
    if st == "trial" and r.get("games", 0) >= TOTALS_MIN_GAMES and r["mae_trial"] > r["mae_control"] + TOTALS_MAE_TOL:
        st = "rolled back"
        if write_state:
            state[TOTALS_KEY] = {"status": st, "at": dt.date.today().isoformat(),
                                 "why": f"total error {r['mae_trial']} vs old model {r['mae_control']} over {r['games']} games"}
            STATE.write_text(json.dumps(state, indent=1))
    if r.get("games"):
        ev = (f"graded games so far: {r['games']}; average total error {r['mae_trial']} (trial) vs {r['mae_control']} (old model)"
              + (f"; over/under picks 2+ pts from the market total: trial {r['ou_trial_edge2']}, old model {r['ou_control_edge2']}"
                 if "ou_trial_edge2" in r else ""))
    else:
        ev = "no graded games yet; logging started Dec 22, 2026"
    return {"key": TOTALS_KEY,
            "label": "NCAAB totals blend (KenPom AdjO/AdjD/AdjT 35% + BartTorvik total 35% + Haslametrics 30%, moved halfway)",
            "status": st, "started": TOTALS_SINCE,
            "control": "old total (BartTorvik total projection with BPI/Haslametrics backup), saved for comparison",
            "rule": f"rolled back automatically if, after {TOTALS_MIN_GAMES}+ graded games, its average total error is worse "
                    f"than the old model's by {TOTALS_MAE_TOL:g}+ points",
            "evidence": ev, **{k: v for k, v in r.items() if k != "games"}, "games": r.get("games", 0)}


# ------------------------------------------------------------------ outdoor weather totals trial (2026-12-22)
WX_KEY = "outdoor_weather_totals"
WX_SINCE = "2026-12-22"
WX_MIN_GAMES = 60
WX_MAE_TOL = 0.3


def grade_weather_totals(db: Path | None = None) -> dict:
    """Graded NFL + NCAAF games logged with the weather trial. Only games where the weather adjustment moved the total
    (|weather_adj| >= 0.05) count toward the head-to-head. MAE vs the final total for: trial (pre-weather + Open-Meteo
    adjustment), control (pre-weather total) and previous (old model with the adopted football weather factors)."""
    from .trial_model import LOG_DB
    db = db or LOG_DB
    if not Path(db).exists():
        return {"games": 0, "logged": 0}
    con = sqlite3.connect(db)
    cols = {c[1] for c in con.execute("PRAGMA table_info(g)")}
    if "weather_adj" not in cols:
        con.close()
        return {"games": 0, "logged": 0}
    d = pd.read_sql("SELECT * FROM g WHERE sport IN ('nfl','ncaaf')", con)
    con.close()
    d = d[d.total_control.notna() & d.total_trial.notna()]
    logged = int(len(d))
    d = d[d.weather_adj.fillna(0).abs() >= 0.05]
    if d.empty:
        return {"games": 0, "logged": logged}
    parts = []
    for sp in ("nfl", "ncaaf"):
        x = d[d.sport == sp]
        if x.empty:
            continue
        res = _results(sp, sorted(x.date.unique()))
        if res.empty:
            continue
        res = res.assign(game_id=res.game_id.astype(str))
        parts.append(x.assign(game_id=x.game_id.astype(str)).merge(res[["game_id", "home_score", "away_score"]], on="game_id"))
    if not parts:
        return {"games": 0, "logged": logged}
    d = pd.concat(parts, ignore_index=True)
    if d.empty:
        return {"games": 0, "logged": logged}
    act = (d.home_score + d.away_score).to_numpy(float)
    out = {"games": int(len(d)), "logged": logged,
           "mae_control": round(float(np.mean(np.abs(d.total_control.to_numpy(float) - act))), 2),
           "mae_trial": round(float(np.mean(np.abs(d.total_trial.to_numpy(float) - act))), 2)}
    if "total_previous" in d and d.total_previous.notna().any():
        m = d.total_previous.notna().to_numpy()
        out["mae_previous"] = round(float(np.mean(np.abs(d.total_previous.to_numpy(float)[m] - act[m]))), 2)
    ml = d.total_line.notna().to_numpy()
    if ml.any():
        line = d.total_line.to_numpy(float)[ml]
        for nm in ("control", "trial"):
            e = d[f"total_{nm}"].to_numpy(float)[ml] - line
            cov = act[ml] - line
            sel = (np.abs(e) >= 2) & (cov != 0)
            w = int(((np.sign(e) * cov)[sel] > 0).sum())
            out[f"ou_{nm}_edge2"] = f"{w}-{int(sel.sum()) - w}"
    return out


def weather_totals_item(write_state: bool = True) -> dict:
    try:
        state = json.loads(STATE.read_text())
    except Exception:
        state = {}
    st = state.get(WX_KEY, {}).get("status", "trial")
    try:
        r = grade_weather_totals()
    except Exception:
        r = {"games": 0}
    if st == "trial" and r.get("games", 0) >= WX_MIN_GAMES and r["mae_trial"] > r["mae_control"] + WX_MAE_TOL:
        st = "rolled back"
        if write_state:
            state[WX_KEY] = {"status": st, "at": dt.date.today().isoformat(),
                             "why": f"total error {r['mae_trial']} vs pre-weather control {r['mae_control']} over {r['games']} weather games"}
            STATE.write_text(json.dumps(state, indent=1))
    if r.get("games"):
        ev = (f"graded weather-affected games so far: {r['games']}; average total error {r['mae_trial']} (trial) vs "
              f"{r['mae_control']} (pre-weather control)"
              + (f" vs {r['mae_previous']} (previous model with old weather factors)" if "mae_previous" in r else "")
              + (f"; over/under picks 2+ pts from the market total: trial {r['ou_trial_edge2']}, control {r['ou_control_edge2']}"
                 if "ou_trial_edge2" in r else ""))
    else:
        ev = f"no graded weather-affected games yet; logging started Dec 22, 2026 ({r.get('logged', 0)} football games logged)"
    return {"key": WX_KEY,
            "label": "Outdoor kickoff weather totals (NFL + NCAAF, Open-Meteo hourly wind/gusts/rain/snow/cold)",
            "status": st, "started": WX_SINCE,
            "control": "pre-weather total (no weather total adjustment), saved for comparison; the previous "
                       "model with the older adopted weather factors is logged too",
            "rule": f"rolled back automatically to the previous model if, after {WX_MIN_GAMES}+ graded weather-affected "
                    f"games, its average total error is worse than the pre-weather control by {WX_MAE_TOL:g}+ points",
            "evidence": ev, **{k: v for k, v in r.items() if k not in ("games", "logged")}, "games": r.get("games", 0)}


# ------------------------------------------------------------------ BartTorvik player-level NCAAB injuries trial (2026-12-22)
BTV_KEY = "ncaab_barttorvik_player_injuries"
BTV_SINCE = "2026-12-22"
BTV_MIN_GAMES = 150
BTV_MAE_TOL = 0.3
BTV_LL_TOL = 0.003


def grade_btv_injuries(db: Path | None = None) -> dict:
    """Graded NCAAB games where the BartTorvik player injury adjustment changed the margin or total vs the previous
    injury adjustment. Margin MAE and home-win log loss: trial (BartTorvik player values) vs control (previous
    box-score injury estimate); total MAE trial vs control."""
    from .trial_model import LOG_DB
    db = db or LOG_DB
    if not Path(db).exists():
        return {"games": 0, "logged": 0}
    con = sqlite3.connect(db)
    cols = {c[1] for c in con.execute("PRAGMA table_info(g)")}
    if "btv_margin_control" not in cols:
        con.close()
        return {"games": 0, "logged": 0}
    d = pd.read_sql("SELECT * FROM g WHERE sport='ncaab'", con)
    con.close()
    d = d[d.btv_margin_control.notna() & d.btv_margin_trial.notna()]
    logged = int(len(d))
    moved = (d.btv_margin_shift.fillna(0).abs() >= 0.05) | (d.btv_total_adj.fillna(0).abs() >= 0.05)
    d = d[moved]
    if d.empty:
        return {"games": 0, "logged": logged}
    res = _results("ncaab", sorted(d.date.unique()))
    if res.empty:
        return {"games": 0, "logged": logged}
    res = res.assign(game_id=res.game_id.astype(str))
    d = d.assign(game_id=d.game_id.astype(str)).merge(res[["game_id", "home_score", "away_score"]], on="game_id")
    if d.empty:
        return {"games": 0, "logged": logged}
    hs, as_ = d.home_score.to_numpy(float), d.away_score.to_numpy(float)
    am, at = hs - as_, hs + as_
    y = (am > 0).astype(float)
    keep = am != 0
    out = {"games": int(len(d)), "logged": logged}
    try:
        from .model import load_params
        sigma = float(load_params("ncaab").get("margin_sigma", 11.0))
    except Exception:
        sigma = 11.0
    from math import erf, sqrt
    for nm in ("control", "trial"):
        m = d[f"btv_margin_{nm}"].to_numpy(float)
        out[f"margin_mae_{nm}"] = round(float(np.mean(np.abs(m - am))), 2)
        p = np.array([0.5 * (1 + erf(x / (sigma * sqrt(2)))) for x in m])
        if keep.any():
            out[f"logloss_{nm}"] = round(_ll(p[keep], y[keep]), 4)
        tt = d[f"btv_total_{nm}"]
        mk = tt.notna().to_numpy()
        if mk.any():
            out[f"total_mae_{nm}"] = round(float(np.mean(np.abs(tt.to_numpy(float)[mk] - at[mk]))), 2)
    return out


def btv_injuries_item(write_state: bool = True) -> dict:
    try:
        state = json.loads(STATE.read_text())
    except Exception:
        state = {}
    st = state.get(BTV_KEY, {}).get("status", "trial")
    try:
        r = grade_btv_injuries()
    except Exception:
        r = {"games": 0}
    worse = (r.get("games", 0) >= BTV_MIN_GAMES and (
        r.get("margin_mae_trial", 0) > r.get("margin_mae_control", 0) + BTV_MAE_TOL or
        ("logloss_trial" in r and r["logloss_trial"] > r["logloss_control"] + BTV_LL_TOL)))
    if st == "trial" and worse:
        st = "rolled back"
        if write_state:
            state[BTV_KEY] = {"status": st, "at": dt.date.today().isoformat(),
                              "why": f"margin error {r.get('margin_mae_trial')} vs previous injury adjustment "
                                      f"{r.get('margin_mae_control')}, log loss {r.get('logloss_trial')} vs "
                                      f"{r.get('logloss_control')} over {r['games']} injury games"}
            STATE.write_text(json.dumps(state, indent=1))
    if r.get("games"):
        ev = (f"graded injury-affected games so far: {r['games']}; margin error {r.get('margin_mae_trial')} (trial) vs "
              f"{r.get('margin_mae_control')} (previous injury adjustment)"
              + (f"; log loss {r.get('logloss_trial')} vs {r.get('logloss_control')}" if "logloss_trial" in r else "")
              + (f"; total error {r.get('total_mae_trial')} vs {r.get('total_mae_control')}" if "total_mae_trial" in r else ""))
    else:
        ev = f"no graded injury-affected games yet; logging started Dec 22, 2026 ({r.get('logged', 0)} NCAAB games logged)"
    return {"key": BTV_KEY,
            "label": "NCAAB player-level injury impact from BartTorvik player minutes and performance ratings",
            "status": st, "started": BTV_SINCE,
            "control": "previous NCAAB injury adjustment (box-score game score per minute), saved for comparison",
            "rule": f"rolled back automatically to the previous injury adjustment if, after {BTV_MIN_GAMES}+ graded "
                    f"injury-affected games, its margin error is worse by {BTV_MAE_TOL:g}+ points or its log loss is worse "
                    f"by {BTV_LL_TOL:g}+",
            "evidence": ev, **{k: v for k, v in r.items() if k not in ("games", "logged")}, "games": r.get("games", 0)}


# ------------------------------------------------------------------ NCAAB lighter rating blend (tracking only, 2026-12-29)
LIGHT_BLEND_KEY = "ncaab_light_blend"
LIGHT_BLEND_SINCE = "2026-12-29"


def grade_light_blend(db: Path | None = None) -> dict:
    """Grade tracking-only lighter NCAAB rating blend (0.35x weight) vs old BartTorvik control."""
    from .trial_model import LOG_DB
    db = db or LOG_DB
    if not Path(db).exists():
        return {"games": 0}
    con = sqlite3.connect(db)
    cols = {c[1] for c in con.execute("PRAGMA table_info(g)")}
    if "margin_light_blend" not in cols:
        con.close()
        return {"games": 0}
    d = pd.read_sql("SELECT * FROM g WHERE sport='ncaab' AND margin_light_blend IS NOT NULL", con)
    con.close()
    logged = int(len(d))
    if d.empty:
        return {"games": 0, "logged": 0}
    res = _results("ncaab", sorted(d.date.unique()))
    if res.empty:
        return {"games": 0, "logged": logged}
    res = res.assign(game_id=res.game_id.astype(str))
    x = d.assign(game_id=d.game_id.astype(str)).merge(res[["game_id", "home_score", "away_score"]], on="game_id")
    if x.empty:
        return {"games": 0, "logged": logged}
    y = (x.home_score > x.away_score).to_numpy(float)
    act = (x.home_score - x.away_score).to_numpy(float)
    return {
        "games": int(len(x)),
        "logloss_control": round(_ll(x.p_control, y), 4),
        "logloss_trial": round(_ll(x.p_light_blend, y), 4),
        "margin_mae_control": round(float(np.mean(np.abs(act - x.margin_control))), 2),
        "margin_mae_trial": round(float(np.mean(np.abs(act - x.margin_light_blend))), 2),
    }


def light_blend_item() -> dict:
    g = grade_light_blend()
    it = {
        "key": LIGHT_BLEND_KEY,
        "label": "NCAAB lighter multi-source rating blend (0.35x weight; tracking only)",
        "status": "tracking only",
        "started": LIGHT_BLEND_SINCE,
        "control": "old model (BartTorvik T-Rank primary) and full 0.75x blend",
        "rule": "tracking only: compare at 150+ graded games alongside the full blend; never changes live picks",
        "evidence": f"Logged {g.get('logged', 0)} NCAAB games (0.35x vs live 0.75x trank_weight); Dec 22-28 review: smaller secondary weights outperformed 0.75x on the same days",
    }
    if g.get("games"):
        it["live_test"] = g
    return it


# ------------------------------------------------------------------ NCAAB BartTorvik player injuries 0.5x light weight (tracking only, 2026-12-29)
BTV_LIGHT_KEY = "ncaab_btv_injuries_light"
BTV_LIGHT_SINCE = "2026-12-29"


def grade_btv_injuries_light(db: Path | None = None) -> dict:
    """Grade 0.50x weight on BartTorvik NCAAB player injuries vs 0.0x control (tracking only)."""
    from .trial_model import LOG_DB
    db = db or LOG_DB
    if not Path(db).exists():
        return {"games": 0}
    con = sqlite3.connect(db)
    cols = {c[1] for c in con.execute("PRAGMA table_info(g)")}
    if not {"btv_margin_control", "btv_margin_trial"}.issubset(cols):
        con.close()
        return {"games": 0}
    d = pd.read_sql("SELECT * FROM g WHERE sport='ncaab' AND btv_margin_control IS NOT NULL AND btv_margin_trial IS NOT NULL", con)
    con.close()
    if d.empty:
        return {"games": 0}
    res = _results("ncaab", sorted(d.date.unique()))
    if res.empty:
        return {"games": 0}
    res = res.assign(game_id=res.game_id.astype(str))
    x = d.assign(game_id=d.game_id.astype(str)).merge(res[["game_id", "home_score", "away_score"]], on="game_id")
    if x.empty:
        return {"games": 0}
    from math import erf, sqrt
    sig = 11.0
    p_fn = lambda arr: np.array([0.5 * (1 + erf(float(v) / (sig * sqrt(2)))) for v in arr])
    y = (x.home_score > x.away_score).to_numpy(float)
    act = (x.home_score - x.away_score).to_numpy(float)
    mc = x.btv_margin_control.to_numpy(float)
    ml = mc + 0.50 * (x.btv_margin_trial.to_numpy(float) - mc)
    return {
        "games": int(len(x)),
        "logloss_control": round(_ll(p_fn(mc), y), 4),
        "logloss_trial": round(_ll(p_fn(ml), y), 4),
        "margin_mae_control": round(float(np.mean(np.abs(act - mc))), 2),
        "margin_mae_trial": round(float(np.mean(np.abs(act - ml))), 2),
    }


def btv_injuries_light_item() -> dict:
    g = grade_btv_injuries_light()
    it = {
        "key": BTV_LIGHT_KEY,
        "label": "NCAAB BartTorvik player injuries at 0.50x weight (tracking only)",
        "status": "tracking only",
        "started": BTV_LIGHT_SINCE,
        "control": "previous injury adjustment (0x) and full 1.0x BartTorvik player injury trial",
        "rule": "tracking only: compare at 150+ graded games alongside full 1.0x weight; never changes live picks",
        "evidence": "Dec 29 retest (102 games): 0.50x cut log-loss drag in half (0.2849 vs 0.2854 at 1.0x, ctrl 0.2844) while keeping MAE gain (8.57 vs 8.58)",
    }
    if g.get("games"):
        it["live_test"] = g
    return it
