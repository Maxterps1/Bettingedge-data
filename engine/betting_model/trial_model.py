"""Live TRIAL model changes with the old model kept as a shadow control (added 2026-12-15).

Owner direction (2026-12-15): promising changes go live as labeled trials if they are not clearly worse out of
sample; the old model stays as a tracked control; a trial that does worse is rolled back automatically.

Margin trials (applied inside model.finalize via apply_margin_trials, only when attach() added the feature columns):
  nba_player_lineup  NBA: player-based, lineup-weighted team strength (player_ratings.py). Replaces the NBA injury
                     model's adjustment (no double count): margin = A*(margin without injury adj) + B*lineup_diff + C.
                     2026-27 test (343 games): log loss 0.6299 -> 0.6184, Brier 0.2195 -> 0.2148, margin MSE 212.6 -> 207.4.
  nhl_goalie_gsax    NHL: projected starter's GSAx/60 (MoneyPuck xG vs goals allowed) difference x 0.23 goals (half the
                     fitted 0.46 because the existing backup-goalie adjustment already covers part of it).
                     Test (448 games): log loss 0.6606 -> 0.6591, Brier 0.2341 -> 0.2334.
  nfl_epa            NFL: nflverse EPA/play net rating difference x 10 points. Mixed test (206 games): margin MSE
                     163.0 -> 161.9, ATS vs close slightly better, log loss 0.6276 -> 0.6287 (slightly worse): trial.
Every finalized row keeps proj_margin_control / p_home_win_control (the old model) next to the trial numbers, and
log_rows() stores both per game in history/trial_model_log.sqlite for the nightly head-to-head (model_trials.py).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("trial_model")
ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "history" / "trials_state.json"
LOG_DB = ROOT / "history" / "trial_model_log.sqlite"
MODEL_VERSION = "locksAI 2026-12-15 trial (player lineups, goalie GSAx, NFL EPA, book signals)"

MARGIN_TRIALS = {
    "nba_player_lineup": {"sport": "nba", "label": "NBA player-based lineup ratings", "A": 0.8856, "B": 0.3782, "C": -0.1055,
                          "col": "trial_lineup_diff", "replaces": "injury_adj"},
    "nhl_goalie_gsax": {"sport": "nhl", "label": "NHL starting goalie GSAx", "B": 0.23, "col": "trial_gsax_diff"},
    "nfl_epa": {"sport": "nfl", "label": "NFL EPA/play team ratings", "B": 10.0, "col": "trial_epa_net"},
    "ncaab_three_source_blend": {"sport": "ncaab", "label": "NCAAB multi-source rating blend (BartTorvik + ESPN BPI + Haslametrics, plus KenPom 35% when available)",
                                 "B": 0.75, "use_trank_weight": True, "col": "trial_ncaab_blend_delta"},
}


# Dec 14 2026: goalie adjustments that overlap the NHL injury/goalie model (injuries.py, save-% goalie delta, live trial).
# Both hit the same NHL projection. Out of sample the injury model's goalie part did slightly better (NHL test log loss
# 0.66492 -> 0.66326, goalie only) than GSAx on top of it (0.6606 -> 0.6591), so GSAx is no longer applied to the margin;
# it is still computed and logged as a comparison (margin_trial in history/trial_model_log.sqlite = live + GSAx).
COMPARE_ONLY = {"nhl_goalie_gsax"}


def _state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def is_live(key: str) -> bool:
    return _state().get(key, {}).get("status", "trial") != "rolled back"


def live_features(sport: str) -> list[str]:
    return [k for k, v in MARGIN_TRIALS.items() if v["sport"] == sport and is_live(k)]


# ------------------------------------------------------------------------------------- live feature columns
def attach(sport: str, games: pd.DataFrame, comp: pd.DataFrame, date: str) -> pd.DataFrame:
    """Add trial feature columns to the target date's components. Fail-soft: on any error the column is absent and
    the game keeps the control projection."""
    if comp is None or comp.empty or not live_features(sport):
        return comp
    comp = comp.copy()
    try:
        if sport == "nba":
            comp["trial_lineup_diff"] = _nba_lineups(games, comp, date)
        elif sport == "nhl":
            comp["trial_gsax_diff"] = _nhl_gsax(games, comp, date)
        elif sport == "nfl":
            from . import nfl_epa
            wf = nfl_epa.walk_forward(nfl_epa.team_games())
            # rating after each team's latest game = the pre-game rating of the next game; use the live join
            comp["trial_epa_net"] = _nfl_current(wf, comp)
        elif sport == "ncaab":
            from .ncaab_backup import three_source_margins
            b = three_source_margins(comp)
            comp["trial_ncaab_blend_delta"] = b["blend_delta"].to_numpy(float)
            comp["trial_ncaab_blend_sources"] = b["blend_sources"].to_numpy(object)
            try:   # 2026-12-22: NCAAB totals blend (KenPom AdjO/AdjD/AdjT + BartTorvik total + Haslametrics)
                from .ncaab_backup import totals_blend
                tb = totals_blend(comp)
                comp["trial_ncaab_total_blend"] = tb["blend_total"].to_numpy(float)
            except Exception as e:
                log.warning("NCAAB totals blend skipped: %r", e)
    except Exception as e:
        log.warning("trial features failed softly for %s: %r", sport, e)
    return comp


def _out_names(sport: str) -> dict:
    """team display name -> set of normalized player names listed Out / Doubtful / IR (ESPN public injuries)."""
    from .data import injuries
    out = {}
    for team, lst in (injuries(sport) or {}).items():
        out[team] = {x.split(" (")[0].strip().lower() for x in lst
                     if any(k in x for k in ("(Out)", "(Doubtful)", "(Injured Reserve)"))}
    return out


def _nba_lineups(games, comp, date):
    from .player_ratings import GAME_MIN, current_values, load_pg
    pg = load_pg("nba")
    vals = current_values("nba", games, pg, asof=date)
    if not vals:
        return np.nan
    _write_values("nba", {k: {**v, "value_pts": round(v["value_pts"] * MARGIN_TRIALS["nba_player_lineup"]["B"], 2)}
                          for k, v in vals.items() if (dt.date.fromisoformat(date) - dt.date.fromisoformat(v["last_game"])).days <= 60})
    outs = _out_names("nba")
    d0 = dt.date.fromisoformat(date)
    res = []
    for r in comp.itertuples():
        diff = 0.0
        for side, sign in (("home", 1), ("away", -1)):
            tid, tname = str(getattr(r, f"{side}_id")), str(getattr(r, f"{side}_name"))
            out = outs.get(tname, set())
            players = [v for v in vals.values() if v["team_id"] == tid and not v["goalie"]
                       and (d0 - dt.date.fromisoformat(v["last_game"])).days <= 21 and v["name"].lower() not in out]
            if not players:
                diff = np.nan
                break
            tot = sum(p["minutes"] for p in players) or 1.0
            k = GAME_MIN["nba"] / tot
            diff += sign * sum(p["value_pts"] * k for p in players)    # value_pts = gmsc-per-min above avg x minutes
        res.append(diff)
    return res


def _nhl_gsax(games, comp, date):
    from .goalies import daily_faceoff
    from .player_ratings import goalie_gsax, load_pg
    gs = goalie_gsax(games, load_pg("nhl"), asof=date)          # name(lower) -> {gsax60, team_id, last_game, starts}
    dfo = daily_faceoff(date)
    _write_values("nhl_goalies", {v["player_id"]: {"name": n, "team_id": v["team_id"], "gsax60": round(v["gsax60"], 3),
                                                   "value_goals": round(v["gsax60"] * MARGIN_TRIALS["nhl_goalie_gsax"]["B"], 3),
                                                   "starts": v["starts"], "last_game": v["last_game"]} for n, v in gs.items()})
    res = []
    for r in comp.itertuples():
        diff = 0.0
        for side, sign in (("home", 1), ("away", -1)):
            name = None
            if not dfo.empty:
                d = dfo[(dfo.team == getattr(r, f"{side}_name")) | (dfo.team_abbr == getattr(r, f"{side}_abbr"))]
                if len(d):
                    name = str(d.iloc[0].goalie or "").lower() or None
            if name is None or name not in gs:     # fall back: the team's most recent starter
                tid = str(getattr(r, f"{side}_id"))
                cands = sorted((v["last_game"], n) for n, v in gs.items() if v["team_id"] == tid)
                name = cands[-1][1] if cands else None
            diff += sign * (gs.get(name, {}).get("gsax60", 0.0) if name else 0.0)
        res.append(diff)
    return res


def _nfl_current(wf: pd.DataFrame, comp: pd.DataFrame):
    from .nfl_epa import DIR  # noqa: F401
    if wf.empty:
        return np.nan
    last = {}
    for r in wf.sort_values("game_date").itertuples():
        last[r.home_team] = (r.home_off, r.home_def)
        last[r.away_team] = (r.away_off, r.away_def)
    # include each team's latest game result: rerun the update step cheaply by taking the rating stored on the
    # following game if any; otherwise the latest pre-game rating (lags one game, conservative)
    res = []
    for r in comp.itertuples():
        h, a = last.get(str(r.home_abbr)), last.get(str(r.away_abbr))
        res.append((h[0] - h[1]) - (a[0] - a[1]) if h and a else np.nan)
    return res


# ------------------------------------------------------------------------------------- margin application
def apply_margin_trials(sport: str, t: pd.DataFrame, prm: dict) -> pd.DataFrame:
    """Called by model.finalize after proj_margin is set. Keeps the old model as *_control columns."""
    feats = [k for k in live_features(sport) if MARGIN_TRIALS[k]["col"] in t]
    if not feats:
        return t
    t = t.copy()
    t["proj_margin_control"] = t["proj_margin"].astype(float)
    m = t["proj_margin"].astype(float).to_numpy()
    used = []
    for k in feats:
        c = MARGIN_TRIALS[k]
        x = pd.to_numeric(t[c["col"]], errors="coerce").to_numpy(float)
        ok = np.isfinite(x)
        if not ok.any():
            continue
        if k in COMPARE_ONLY:
            t["gsax_compare_margin"] = np.where(ok, m + c["B"] * np.nan_to_num(x), m)
            used.append(k + " (comparison only)")
            continue
        if "A" in c:
            rep = pd.to_numeric(t.get(c["replaces"], 0.0), errors="coerce") if c.get("replaces") in t else 0.0
            rep = np.nan_to_num(np.asarray(rep, float) * np.ones(len(t)))
            base = m - rep
            new = c["A"] * base + c["B"] * x + c["C"]          # replaces the injury-model adjustment
            m = np.where(ok, new, m)
        else:
            b_coef = float(prm.get("trank_weight", c["B"])) if c.get("use_trank_weight") else float(c["B"])
            if k == "ncaab_three_source_blend":
                t["proj_margin_light_blend"] = np.where(ok, t["proj_margin_control"].to_numpy(float) + 0.35 * x, t["proj_margin_control"].to_numpy(float))
            m = np.where(ok, m + b_coef * x, m)
        used.append(k)
    t["proj_margin"] = m
    t["trial_features"] = ",".join(used)
    t["model_version"] = MODEL_VERSION if used else ""
    return t


def control_probs(sport: str, t: pd.DataFrame, prm: dict) -> pd.DataFrame:
    """p_home_win_control from proj_margin_control (same total), for the head-to-head log."""
    if "proj_margin_control" not in t:
        return t
    from .config import SPORTS
    from .probability import HockeyGame, normal_win_prob
    if sport == "nhl":
        tot = t["proj_total"].astype(float)
        mc = t["proj_margin_control"].astype(float)
        t["p_home_win_control"] = [HockeyGame((T + M) / 2, (T - M) / 2, SPORTS[sport].extra["ot_home_win"], prm["en_shift"]).p_home_ml()
                                   for T, M in zip(tot, mc)]
    else:
        t["p_home_win_control"] = [normal_win_prob(m, prm["margin_sigma"]) for m in t["proj_margin_control"]]
    return t


def log_rows(sport: str, t: pd.DataFrame, db: Path | None = None) -> int:
    """Upsert control vs trial per game (the last pre-game write wins). Graded nightly by model_trials.py."""
    db = db or LOG_DB
    if t is None or t.empty or ("proj_margin_control" not in t and not (
            sport in WEATHER_SPORTS and "proj_total_weather_control" in t) and not (
            sport == "ncaab" and "btv_margin_control" in t)):
        return 0
    if "proj_margin_control" not in t:   # football totals-only weather trial: margin control = live margin
        t = t.copy()
        t["proj_margin_control"] = t["proj_margin"].astype(float)
        t["p_home_win_control"] = t["p_home_win"].astype(float)
    db.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS g (sport TEXT, game_id TEXT, date TEXT, start_utc TEXT, home TEXT, away TEXT, "
                "features TEXT, margin_control REAL, margin_trial REAL, p_control REAL, p_trial REAL, spread_home REAL, "
                "p_ml_home_mkt REAL, logged_at TEXT, PRIMARY KEY (sport, game_id))")
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    try:
        from .model import load_params
        prm_en = float(load_params(sport).get("en_shift", 0.12))
    except Exception:
        prm_en = 0.12
    for r in t.itertuples():
        try:
            if str(getattr(r, "start_utc", "")) and pd.Timestamp(r.start_utc) <= pd.Timestamp.now(tz="UTC"):
                continue          # never overwrite after tip
        except Exception:
            pass
        try:  # 2026-12-22 NCAAB totals blend trial: old total (proj_total_control) vs live total, plus the market total
            for col in ("total_control", "total_trial", "total_line", "margin_light_blend", "p_light_blend"):
                if col not in {c[1] for c in con.execute("PRAGMA table_info(g)")}:
                    con.execute(f"ALTER TABLE g ADD COLUMN {col} REAL")
        except sqlite3.Error:
            pass
        con.execute("INSERT OR REPLACE INTO g (sport, game_id, date, start_utc, home, away, features, margin_control, "
                    "margin_trial, p_control, p_trial, spread_home, p_ml_home_mkt, logged_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (sport, str(r.game_id), str(r.date), str(getattr(r, "start_utc", "")), str(getattr(r, "home_name", "")),
                     str(getattr(r, "away_name", "")), str(getattr(r, "trial_features", "")),
                     float(r.proj_margin_control), _trial_margin(sport, r),
                     float(getattr(r, "p_home_win_control", np.nan)), _trial_prob(sport, r, prm_en),
                     _fl(getattr(r, "spread_home", None)), _fl(getattr(r, "p_ml_home_mkt", None)), now))
        if sport == "ncaab" and hasattr(r, "proj_margin_light_blend"):
            mlb = _fl(getattr(r, "proj_margin_light_blend", None))
            if mlb is not None:
                from .probability import normal_win_prob
                from .config import SPORTS as _SP
                plb = normal_win_prob(mlb, _SP["ncaab"].margin_sigma)
                con.execute("UPDATE g SET margin_light_blend=?, p_light_blend=? WHERE sport=? AND game_id=?", (mlb, plb, sport, str(r.game_id)))
        if sport in WEATHER_SPORTS and hasattr(r, "proj_total_weather_control"):
            try:  # 2026-12-22 outdoor weather totals trial: control = total without the weather adjustment
                tc = _fl(getattr(r, "proj_total_weather_control", None))
                tt = _fl(getattr(r, "proj_total", None))
                con.execute("UPDATE g SET total_control=?, total_trial=?, total_line=? WHERE sport=? AND game_id=?",
                            (tc if tc is not None else tt, tt, _fl(getattr(r, "total", None)), sport, str(r.game_id)))
                for col in ("weather_adj", "total_previous"):
                    if col not in {c[1] for c in con.execute("PRAGMA table_info(g)")}:
                        con.execute(f"ALTER TABLE g ADD COLUMN {col} REAL")
                con.execute("UPDATE g SET weather_adj=?, total_previous=? WHERE sport=? AND game_id=?",
                            (_fl(getattr(r, "wx_trial_adj", None)), _fl(getattr(r, "proj_total_weather_previous", None)),
                             sport, str(r.game_id)))
                if not str(getattr(r, "trial_features", "") or "").count(WEATHER_TOTAL_TRIAL) and \
                        abs(float(_fl(getattr(r, "wx_trial_adj", None)) or 0.0)) >= 0.005:
                    con.execute("UPDATE g SET features=? WHERE sport=? AND game_id=?",
                                (",".join(x for x in (str(getattr(r, "trial_features", "") or ""), WEATHER_TOTAL_TRIAL)
                                          if x and x != "nan"), sport, str(r.game_id)))
            except (sqlite3.Error, TypeError, ValueError):
                pass
        if sport == "ncaab":
            try:
                tc = _fl(getattr(r, "proj_total_control", None))
                tt = _fl(getattr(r, "proj_total", None))
                con.execute("UPDATE g SET total_control=?, total_trial=?, total_line=? WHERE sport=? AND game_id=?",
                            (tc if tc is not None else tt, tt, _fl(getattr(r, "total", None)), sport, str(r.game_id)))
            except (sqlite3.Error, TypeError, ValueError):
                pass
        if sport == "ncaab" and hasattr(r, "btv_margin_control"):
            try:  # 2026-12-22 BartTorvik player-level NCAAB injuries trial vs previous injury adjustment
                for col in ("btv_margin_control", "btv_margin_trial", "btv_total_control", "btv_total_trial",
                            "btv_margin_shift", "btv_total_adj"):
                    if col not in {c[1] for c in con.execute("PRAGMA table_info(g)")}:
                        con.execute(f"ALTER TABLE g ADD COLUMN {col} REAL")
                con.execute("UPDATE g SET btv_margin_control=?, btv_margin_trial=?, btv_total_control=?, btv_total_trial=?, "
                            "btv_margin_shift=?, btv_total_adj=? WHERE sport=? AND game_id=?",
                            (_fl(getattr(r, "btv_margin_control", None)), _fl(getattr(r, "btv_margin_trial", None)),
                             _fl(getattr(r, "btv_total_control", None)), _fl(getattr(r, "btv_total_trial_logged", None)),
                             _fl(getattr(r, "btv_margin_shift", None)), _fl(getattr(r, "btv_total_adj", None)),
                             sport, str(r.game_id)))
            except (sqlite3.Error, TypeError, ValueError):
                pass
        n += 1
    con.commit()
    con.close()
    if sport == "ncaab":
        try:
            from . import ratings_h2h
            ratings_h2h.log_ncaab_slate(t)
        except Exception:
            pass
    elif sport == "nba":
        try:
            from . import nba_context_trials
            nba_context_trials.log_nba_slate(t)
        except Exception:
            pass
    return n


def _trial_margin(sport: str, r) -> float:
    """Logged trial margin: the live margin, or for NHL the comparison-only GSAx margin (live + GSAx) when present."""
    v = getattr(r, "gsax_compare_margin", None)
    if sport == "nhl" and v is not None and np.isfinite(float(v)):
        return float(v)
    return float(r.proj_margin)


def _trial_prob(sport: str, r, en_shift: float = 0.12) -> float:
    v = getattr(r, "gsax_compare_margin", None)
    if sport == "nhl" and v is not None and np.isfinite(float(v)):
        from .config import SPORTS
        from .probability import HockeyGame
        tot = float(r.proj_total)
        m = float(v)
        return float(HockeyGame((tot + m) / 2, (tot - m) / 2, SPORTS[sport].extra["ot_home_win"], en_shift).p_home_ml())
    return float(r.p_home_win)


def _fl(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _write_values(key: str, table: dict):
    """Shared player value table (history/player_value.json) for injuries.py and anyone else:
    nba: value_pts = home-margin points the team loses when the player sits (replacement minutes spread over the roster);
    nhl_goalies: gsax60 and value_goals = goals of margin vs an average starter. Written on every live run."""
    from .player_ratings import read_value_table, write_value_table
    cur = read_value_table().get("sports", {})
    cur[key] = table
    write_value_table(cur, {"updated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "source": "ESPN public box scores (+ MoneyPuck xG for goalies); betting_model/player_ratings.py",
                            "nba": "value_pts = margin points lost if the player sits (trial coefficient B x per-minute game score above average x minutes)",
                            "nhl_goalies": "gsax60 = goals saved above expected per 60 (shrunk); value_goals = trial goals of margin vs average"})


TOTAL_TRIAL = "ncaab_totals_blend"
TOTAL_BLEND_SHARE = 0.5   # move halfway from the current total toward the KenPom/BartTorvik/Haslametrics blend


def apply_total_trials(sport: str, t: pd.DataFrame) -> pd.DataFrame:
    """NCAAB totals trial (2026-12-22). Keeps the old total as proj_total_control. Fail-soft."""
    if sport != "ncaab" or t is None or t.empty or "trial_ncaab_total_blend" not in t or not is_live(TOTAL_TRIAL):
        return t
    t = t.copy()
    base = t["proj_total"].astype(float).to_numpy()
    t["proj_total_control"] = base
    b = pd.to_numeric(t["trial_ncaab_total_blend"], errors="coerce").to_numpy(float)
    ok = np.isfinite(b)
    t["proj_total"] = np.where(ok, base + TOTAL_BLEND_SHARE * (b - base), base)
    if ok.any():
        prev = t["trial_features"].astype(str) if "trial_features" in t else pd.Series("", index=t.index)
        t["trial_features"] = [((p + ",") if p and p != "nan" else "") + TOTAL_TRIAL if o else p for p, o in zip(prev, ok)]
    return t


# ------------------------------------------------------------------ outdoor weather totals trial (2026-12-22)
WEATHER_SPORTS = ("nfl", "ncaaf")
WEATHER_TOTAL_TRIAL = "outdoor_weather_totals"


def apply_weather_total_trial(sport: str, t: pd.DataFrame) -> pd.DataFrame:
    """NFL/NCAAF outdoor weather totals trial (2026-12-22).

    Replaces the older adopted football weather total factors (football.py wind/cold/precip, column weather_adj) with
    the Open-Meteo kickoff adjustment (weather.total_adjustment, column wx_trial_adj), so weather is never counted twice.
      control (proj_total_weather_control) = the total before ANY weather total adjustment ("pre-weather total")
      trial   (live proj_total)            = control + Open-Meteo weather adjustment
      previous model (proj_total_weather_previous) = control + old adopted weather factors (logged as total_previous)
    If the trial is rolled back (history/trials_state.json), the live total goes back to the previous model.
    Fail-soft."""
    if sport not in WEATHER_SPORTS or t is None or t.empty or "wx_trial_adj" not in t:
        return t
    t = t.copy()
    base = t["proj_total"].astype(float).to_numpy()
    old = (pd.to_numeric(t["weather_adj"], errors="coerce").fillna(0.0).to_numpy(float)
           if "weather_adj" in t else np.zeros(len(t)))
    pre = base - old
    t["proj_total_weather_previous"] = base
    t["proj_total_weather_control"] = pre
    live = is_live(WEATHER_TOTAL_TRIAL)
    adj = pd.to_numeric(t["wx_trial_adj"], errors="coerce").fillna(0.0).to_numpy(float)
    t["proj_total"] = pre + adj if live else base
    moved = np.abs(adj) >= 0.005
    if live and moved.any():
        prev = t["trial_features"].astype(str) if "trial_features" in t else pd.Series("", index=t.index)
        t["trial_features"] = [((p + ",") if p and p != "nan" else "") + WEATHER_TOTAL_TRIAL if m else p
                               for p, m in zip(prev, moved)]
    if "wx_trial_note" in t and not live:
        t["wx_trial_note"] = t["wx_trial_note"].astype(str).str.replace(
            r"outdoor, [-\d.]+ pts total, trial", "trial rolled back", regex=True)
    t["wx_trial_applied"] = adj if live else 0.0
    return t


# ------------------------------------------------------------------ BartTorvik player-level NCAAB injuries trial (2026-12-22)
BTV_INJURY_TRIAL = "ncaab_barttorvik_player_injuries"


def apply_btv_injury_trial(sport: str, t: pd.DataFrame) -> pd.DataFrame:
    """NCAAB: the live injury adjustment already uses BartTorvik player replacement values when the trial is live
    (injuries.py). Keep the previous injury adjustment as the control:
      margin control = live proj_margin - btv_margin_shift      (shift = live injury adj - previous injury adj)
      total  trial   = live proj_total + btv_total_adj
      total  control = live proj_total (before the BartTorvik injury total adjustment)
    When the NCAAB margin blend trial already set proj_margin_control, the same shift is removed from it, so that
    trial's own control keeps the previous injury adjustment. Fail-soft."""
    if sport != "ncaab" or t is None or t.empty or "btv_margin_shift" not in t:
        return t
    t = t.copy()
    shift = pd.to_numeric(t["btv_margin_shift"], errors="coerce").fillna(0.0).to_numpy(float)
    tadj = (pd.to_numeric(t["btv_total_adj"], errors="coerce").fillna(0.0).to_numpy(float)
            if "btv_total_adj" in t else np.zeros(len(t)))
    base_m = t["proj_margin"].astype(float).to_numpy()
    if "proj_margin_control" in t:
        t["proj_margin_control"] = t["proj_margin_control"].astype(float).to_numpy() - shift
    else:
        t["proj_margin_control"] = base_m - shift
    t["btv_margin_trial"] = base_m
    t["btv_margin_control"] = base_m - shift
    base_t = t["proj_total"].astype(float).to_numpy()
    t["btv_total_control"] = base_t
    t["proj_total"] = base_t + tadj
    t["btv_total_trial_logged"] = base_t + tadj
    moved = (np.abs(shift) >= 0.005) | (np.abs(tadj) >= 0.005)
    if moved.any() and is_live(BTV_INJURY_TRIAL):
        prev = t["trial_features"].astype(str) if "trial_features" in t else pd.Series("", index=t.index)
        t["trial_features"] = [((p + ",") if p and p != "nan" else "") + BTV_INJURY_TRIAL if m else p
                               for p, m in zip(prev, moved)]
    return t
