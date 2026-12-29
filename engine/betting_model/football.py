"""Football (NFL, NCAAF) situational factors, all computed from information available before kickoff.

Home view: positive values help the home team (margin factors) or raise the total (total factors).
  rest_diff   : home rest days minus away rest days, each clipped to 4..14 (week 1 / unknown = 7)
  bye_diff    : home coming off a bye (12+ days) minus away coming off a bye
  short_week  : away on a short week (<= 5 days) minus home on a short week
  travel      : (away travel km - home travel km) / 1000, from each team's usual home city to the venue
  tz_shift    : away team's time-zone hours crossed minus home team's
  qb_change   : NFL only. away starter is not the team's usual starter minus the same for home (1/0). In the
                backtest the actual starter is used (normally announced before kickoff); live it comes from
                ESPN's injury report (usual starter listed Out or Doubtful).
Total factors (outdoor games only; ESPN venue `indoor` flag; domes get 0):
  wind        : max(wind mph at kickoff - 10, 0)
  cold        : max(45 F - temperature, 0) / 10
  precip      : 1 if precipitation >= 0.5 mm in the kickoff hour
Weather: Open-Meteo archive (past games) and forecast (next 16 days); geocoding: Open-Meteo geocoding API.
Coefficients are fitted on 2025-26 and adopted only if 2026-27 log loss AND MAE both improve
(football_backtest.py -> calibration.json[sport].factors).
"""
from __future__ import annotations

import datetime as dt
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .fetch import get_json

MARGIN_FACTORS = ["rest_diff", "bye_diff", "short_week", "travel", "tz_shift", "qb_change"]
TOTAL_FACTORS = ["wind", "cold", "precip"]
STATES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
          "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
          "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
          "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
          "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
          "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
          "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
          "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
          "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
          "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming", "PR": "Puerto Rico"}
GEO = "https://geocoding-api.open-meteo.com/v1/search?name={q}&count=10&language=en&format=json"


# ------------------------------------------------------------------------------------------------ geography
def geocode(city: str | None, state: str | None) -> dict | None:
    """{lat, lon, tz} for an ESPN venue city/state (cached for 90 days)."""
    if not city:
        return None
    j = get_json(GEO.format(q=str(city).replace(" ", "+")), "geocode", max_age_s=90 * 86400, source="Open-Meteo geocoding")
    res = (j or {}).get("results") or []
    if not res:
        return None
    want = STATES.get(str(state or "").upper())
    pick = next((r for r in res if want and r.get("admin1") == want), None) or \
        next((r for r in res if not want and r.get("country_code") != "US"), None) or res[0]
    return {"lat": pick["latitude"], "lon": pick["longitude"], "tz": pick.get("timezone")}


def _km(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    p1, p2 = math.radians(a["lat"]), math.radians(b["lat"])
    dl = math.radians(b["lon"] - a["lon"])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(min(1.0, h)))


def _tz_hours(tz: str | None, when: dt.datetime) -> float | None:
    try:
        return ZoneInfo(tz).utcoffset(when).total_seconds() / 3600
    except Exception:
        return None


def locations(games: pd.DataFrame) -> tuple[dict, dict]:
    """(venue_key -> geo, team_id -> geo of the city it plays most home games in)."""
    g = games.copy()
    g["vkey"] = list(zip(g.get("venue_city", pd.Series([None] * len(g))), g.get("venue_state", pd.Series([None] * len(g)))))
    keys = sorted({k for k in g.vkey if k[0]})
    with ThreadPoolExecutor(8) as ex:
        geos = dict(zip(keys, ex.map(lambda k: geocode(*k), keys)))
    home = defaultdict(Counter)
    for r in g[~g.neutral.astype(bool)].itertuples(index=False):
        if r.vkey[0]:
            home[r.home_id][r.vkey] += 1
    team = {t: geos.get(c.most_common(1)[0][0]) for t, c in home.items() if c}
    return geos, team


# ------------------------------------------------------------------------------------------------ weather
ARCHIVE = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat:.3f}&longitude={lon:.3f}&start_date={s}"
           "&end_date={e}&hourly=temperature_2m,wind_speed_10m,precipitation&wind_speed_unit=mph&temperature_unit=fahrenheit&timezone=UTC")
FORECAST = ("https://api.open-meteo.com/v1/forecast?latitude={lat:.3f}&longitude={lon:.3f}&hourly=temperature_2m,"
            "wind_speed_10m,precipitation&wind_speed_unit=mph&temperature_unit=fahrenheit&timezone=UTC&forecast_days=16")


def _hourly(j) -> dict:
    h = (j or {}).get("hourly") or {}
    return {t: (tp, w, pr) for t, tp, w, pr in zip(h.get("time", []), h.get("temperature_2m", []),
                                                    h.get("wind_speed_10m", []), h.get("precipitation", []))}


def weather_table(games: pd.DataFrame, geos: dict, today: dt.date) -> pd.DataFrame:
    """game_id, temp_f, wind_mph, precip_mm at the kickoff hour for outdoor games (NaN when unknown)."""
    g = games[games.get("indoor", pd.Series(False, index=games.index)).fillna(False).astype(bool) == False].copy()  # noqa: E712
    if g.empty:
        return pd.DataFrame(columns=["game_id", "temp_f", "wind_mph", "precip_mm"])
    g["t"] = pd.to_datetime(g.start_utc, utc=True)
    g["vkey"] = list(zip(g.venue_city, g.venue_state))
    g["season_y"] = g.t.dt.year.where(g.t.dt.month >= 6, g.t.dt.year - 1)
    hist_end = today - dt.timedelta(days=6)       # the archive lags about 5 days; newer games use the forecast API
    jobs = {}
    for (vk, sy), sub in g.groupby(["vkey", "season_y"]):
        geo = geos.get(vk)
        if not geo:
            continue
        s, e = sub.t.min().date(), min(sub.t.max().date(), hist_end)
        if s <= e:
            jobs[("a", vk, sy)] = ARCHIVE.format(lat=geo["lat"], lon=geo["lon"], s=f"{sy}-08-15",
                                                 e=min(dt.date(sy + 1, 2, 20), hist_end).isoformat())
        if sub.t.max().date() > hist_end:
            jobs[("f", vk)] = FORECAST.format(lat=geo["lat"], lon=geo["lon"])

    def run(item):
        k, url = item
        age = None if k[0] == "a" and dt.date(k[2] + 1, 2, 20) < hist_end else (6 * 3600 if k[0] == "a" else 3 * 3600)
        return k, _hourly(get_json(url, "openmeteo", max_age_s=age, source="Open-Meteo weather", timeout=40))
    with ThreadPoolExecutor(4) as ex:
        data = dict(ex.map(run, jobs.items()))
    rows = []
    for r in g.itertuples(index=False):
        key = r.t.floor("h").strftime("%Y-%m-%dT%H:00")
        v = data.get(("a", r.vkey, r.season_y), {}).get(key) or data.get(("f", r.vkey), {}).get(key)
        if v:
            rows.append({"game_id": r.game_id, "temp_f": v[0], "wind_mph": v[1], "precip_mm": v[2]})
    return pd.DataFrame(rows, columns=["game_id", "temp_f", "wind_mph", "precip_mm"])


# ------------------------------------------------------------------------------------------------ QBs (NFL)
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={gid}"


def _starting_qbs(j) -> dict:
    """team_id -> (athlete id, name) of the QB with the most pass attempts in a finished game."""
    out = {}
    for t in ((j or {}).get("boxscore") or {}).get("players", []):
        tid = str((t.get("team") or {}).get("id"))
        for st in t.get("statistics", []):
            if st.get("name") != "passing":
                continue
            keys = st.get("keys") or []
            best = None
            for a in st.get("athletes", []):
                try:
                    ca = a["stats"][keys.index("completions/passingAttempts")]
                    att = int(str(ca).split("/")[1])
                except Exception:
                    att = 0
                if best is None or att > best[0]:
                    best = (att, a["athlete"].get("id"), a["athlete"].get("displayName"))
            if best:
                out[tid] = (best[1], best[2])
    return out


def qb_starters(games: pd.DataFrame) -> dict:
    """game_id -> {team_id: (qb id, name)} for completed NFL games (ESPN summaries, cached forever)."""
    done = games[games.completed]
    def one(gid):
        return gid, _starting_qbs(get_json(SUMMARY.format(gid=gid), "espn_nfl_summary_final", max_age_s=None,
                                           source="ESPN nfl summary (starting QB)"))
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, list(done.game_id)))


def qb_change_table(games: pd.DataFrame, starters: dict, live_out: dict | None = None) -> pd.DataFrame:
    """Per game: home_qb_change, away_qb_change (1 = starter differs from the team's most frequent starter so far
    this season, or last season's if none yet). live_out: {team_id: True} for scheduled games whose usual starter is
    listed Out/Doubtful."""
    g = games.sort_values("start_utc")
    starts = defaultdict(Counter)       # (season, team) -> Counter(qb id)
    last_season_usual = {}
    rows = []
    seasons = list(dict.fromkeys(g.season))
    for r in g.itertuples(index=False):
        rec = {"game_id": r.game_id}
        st = starters.get(r.game_id, {})
        for side in ("home", "away"):
            tid = str(getattr(r, f"{side}_id"))
            c = starts[(r.season, tid)]
            usual = c.most_common(1)[0][0] if c else last_season_usual.get((r.season, tid))
            if r.completed and tid in st:
                rec[f"{side}_qb_change"] = float(usual is not None and st[tid][0] != usual)
            elif not r.completed and live_out is not None:
                rec[f"{side}_qb_change"] = float(bool(live_out.get(tid)))
            else:
                rec[f"{side}_qb_change"] = 0.0
            rec[f"{side}_usual_qb"] = usual
        rows.append(rec)
        for side in ("home", "away"):
            tid = str(getattr(r, f"{side}_id"))
            if tid in st:
                starts[(r.season, tid)][st[tid][0]] += 1
                i = seasons.index(r.season)
                if i + 1 < len(seasons):
                    last_season_usual[(seasons[i + 1], tid)] = starts[(r.season, tid)].most_common(1)[0][0]
    return pd.DataFrame(rows)


def live_qb_out(injury_json, usual_names: dict) -> dict:
    """From ESPN's NFL injury report: {team_id: True} when the team's usual starting QB is Out or Doubtful.
    usual_names: team display name -> usual starter name."""
    out = {}
    for t in (injury_json or {}).get("injuries", []):
        team = t.get("displayName", "")
        usual = usual_names.get(team)
        if not usual:
            continue
        for i in t.get("injuries", []):
            ath = (i.get("athlete") or {})
            if ath.get("displayName") == usual and i.get("status") in ("Out", "Doubtful", "Injured Reserve"):
                out[team] = True
    return out


# ------------------------------------------------------------------------------------------------ all factors
def football_factors(sport: str, games: pd.DataFrame, today: dt.date, qb: bool = True,
                     live_qb: dict | None = None) -> pd.DataFrame:
    """One row per game with every football factor (home view). `games` must have add_rest() columns."""
    g = games.copy()
    out = pd.DataFrame({"game_id": g.game_id.values})
    rh = g["rest_home"].fillna(7).clip(4, 14).to_numpy(float)
    ra = g["rest_away"].fillna(7).clip(4, 14).to_numpy(float)
    out["rest_diff"] = rh - ra
    out["bye_diff"] = (rh >= 12).astype(float) - (ra >= 12).astype(float)
    out["short_week"] = (ra <= 5).astype(float) - (rh <= 5).astype(float)
    try:
        geos, team = locations(g)
    except Exception:
        geos, team = {}, {}
    trav, tzs = [], []
    for r in g.itertuples(index=False):
        v = geos.get((getattr(r, "venue_city", None), getattr(r, "venue_state", None)))
        hg, ag = team.get(r.home_id), team.get(r.away_id)
        trav.append((_km(ag, v) - _km(hg, v)) / 1000 if v and hg and ag else 0.0)
        when = pd.Timestamp(r.start_utc).to_pydatetime()
        tv = _tz_hours(v["tz"], when) if v else None
        th = _tz_hours(hg["tz"], when) if hg else None
        ta = _tz_hours(ag["tz"], when) if ag else None
        tzs.append(abs(ta - tv) - abs(th - tv) if None not in (tv, th, ta) else 0.0)
    out["travel"], out["tz_shift"] = trav, tzs
    if sport == "nfl" and qb:
        try:
            q = qb_change_table(g, qb_starters(g), live_qb)
            out = out.merge(q[["game_id", "home_qb_change", "away_qb_change"]], on="game_id", how="left")
            out["qb_change"] = out.away_qb_change.fillna(0) - out.home_qb_change.fillna(0)
            out = out.drop(columns=["home_qb_change", "away_qb_change"])
        except Exception:
            out["qb_change"] = 0.0
    else:
        out["qb_change"] = 0.0
    try:
        w = weather_table(g, geos, today)
    except Exception:
        w = pd.DataFrame(columns=["game_id", "temp_f", "wind_mph", "precip_mm"])
    out = out.merge(w, on="game_id", how="left")
    out["wind"] = (out.wind_mph.fillna(0) - 10).clip(lower=0)
    out["cold"] = ((45 - out.temp_f.fillna(60)).clip(lower=0)) / 10
    out["precip"] = (out.precip_mm.fillna(0) >= 0.5).astype(float)
    return out


# ------------------------------------------------------------------------------------------------ live use
INJ_URL = "https://site.api.espn.com/apis/site/v2/sports/{path}/injuries"
STATUS_PLAY = {"Out": "0%", "Doubtful": "25%", "Questionable": "75%", "Suspension": "0%"}   # documented defaults
POS_ORDER = {"QB": 0, "RB": 1, "WR": 1, "TE": 2, "OT": 2, "T": 2, "G": 3, "C": 3, "OL": 3, "DE": 2, "DT": 3,
             "LB": 3, "CB": 2, "S": 3, "K": 4, "P": 5, "LS": 6}


def espn_injuries(sport: str) -> dict:
    from .config import SPORTS
    return get_json(INJ_URL.format(path=SPORTS[sport].espn_path), f"espn_{sport}_inj", max_age_s=1800,
                    source=f"ESPN {sport} injuries") or {}


def injury_notes(inj: dict, team_name: str, usual_qb: str | None, limit: int = 8) -> list[dict]:
    """Notes for one team in the site's injuries.json layout (plain strings)."""
    out = []
    for t in inj.get("injuries", []):
        if t.get("displayName") != team_name:
            continue
        for i in t.get("injuries", []):
            st = i.get("status", "")
            if st not in STATUS_PLAY:
                continue
            a = i.get("athlete") or {}
            pos = ((a.get("position") or {}).get("abbreviation") or "").upper()
            name = a.get("displayName") or ""
            if pos == "QB":
                impact = "starting QB" if usual_qb and name == usual_qb else "backup QB"
            else:
                impact = f"{pos or 'player'}, information only"
            out.append({"team": team_name, "player": name, "status": st, "play_prob": STATUS_PLAY[st] + " (default)",
                        "impact": impact, "_o": (0 if impact == "starting QB" else 1, POS_ORDER.get(pos, 4), st != "Out")})
    out.sort(key=lambda x: x["_o"])
    return [{k: v for k, v in x.items() if k != "_o"} for x in out[:limit]]


def apply_live(sport: str, games: pd.DataFrame, comp: pd.DataFrame, date: str, prm: dict, weather_date: str | None = None):
    """Adds adopted football factors to comp (adj_home for margin factors, adj_total for total factors) and
    returns (comp, injury entries for injuries.json, {game_id: short weather/QB text}).
    `games` must already have rest columns."""
    # weather_date: the real "today" for the weather cache. Week-ahead projections pass it so every target date reuses the same
    # Open-Meteo requests (the archive URL ends at weather_date - 6 days) instead of refetching every venue per date.
    today = dt.date.fromisoformat(weather_date or date)
    comp = comp.copy()
    if "adj_total" not in comp:
        comp["adj_total"] = 0.0
    inj = espn_injuries(sport)
    usual_name, live = {}, {}
    if sport == "nfl":
        try:
            st = qb_starters(games)
            names = {qid: nm for d in st.values() for qid, nm in d.values()}
            q = qb_change_table(games, st)
            for r in comp.itertuples(index=False):
                row = q[q.game_id == r.game_id]
                if len(row):
                    for side in ("home", "away"):
                        uid = row.iloc[0][f"{side}_usual_qb"]
                        if uid:
                            usual_name[getattr(r, f"{side}_name")] = names.get(uid)
            out_by_name = live_qb_out(inj, usual_name)
            for r in comp.itertuples(index=False):
                for side in ("home", "away"):
                    if out_by_name.get(getattr(r, f"{side}_name")):
                        live[str(getattr(r, f"{side}_id"))] = True
        except Exception:
            pass
    ff = football_factors(sport, games, today, live_qb=live)
    fac = {k: v for k, v in (prm.get("factors") or {}).items() if v.get("adopted")}
    qbp = prm.get("qb_value") or {}
    if sport == "nfl" and qbp.get("adopted"):
        fac.pop("qb_change", None)          # the QB value adjustment replaces the yes/no QB-change factor
    qb_adj = {}
    if sport == "nfl" and not qbp.get("rolled_back"):
        try:
            from .qb_value import live_adjustments as qb_live
            qb_adj = qb_live(games, comp, inj, qbp)
        except Exception as e:
            print(f"NFL QB adjustment failed softly: {e!r}")
    pos_adj = {}
    if sport == "nfl":
        try:
            from .nfl_pos_inj import live_adjustments as pos_live
            pos_adj = pos_live(comp, inj, prm.get("pos_injury") or {})
        except Exception as e:
            print(f"NFL positional injury adjustment failed softly: {e!r}")
    for c in ("injury_adj", "weather_adj"):
        comp[c] = 0.0
    comp["shadow_margin_adj"] = 0.0   # control model = live margin minus the trial adjustments
    comp["injury_notes"], comp["weather_note"] = "", ""
    if sport == "ncaaf":
        comp["injury_notes"] = "NCAAF: no usable starting-QB injury data (ESPN college injury list is nearly empty, no depth charts); no injury adjustment"
    x = comp[["game_id"]].merge(ff, on="game_id", how="left")
    indoor = dict(zip(games.game_id, games.get("indoor", pd.Series(False, index=games.index)).fillna(False).astype(bool)))
    info = {}
    for i, (idx, r) in enumerate(zip(comp.index, x.itertuples(index=False))):
        txt = []
        if indoor.get(r.game_id):
            comp.at[idx, "weather_note"] = "indoors (dome or closed roof): no weather effect"
        elif pd.notna(getattr(r, "wind_mph", np.nan)):
            txt.append(f"kickoff weather {r.temp_f:.0f}F, wind {r.wind_mph:.0f} mph, precip {r.precip_mm:.1f} mm")
            comp.at[idx, "weather_note"] = (f"kickoff forecast {r.temp_f:.0f}F, wind {r.wind_mph:.0f} mph, "
                                            f"precipitation {r.precip_mm:.1f} mm")
        else:
            comp.at[idx, "weather_note"] = "outdoors, no kickoff forecast yet"
        if getattr(r, "qb_change", 0):
            txt.append("usual starting QB listed out or doubtful")
        for k, v in fac.items():
            val = float(getattr(r, k, 0) or 0)
            if not val:
                continue
            col = "adj_total" if v.get("target") == "total" else "adj_home"
            comp.at[idx, col] = float(comp.at[idx, col]) + float(v["coef"]) * val
            comp.at[idx, "adj_notes"] = str(comp.at[idx, "adj_notes"]) + f"{k} {float(v['coef']) * val:+.2f} pts ({v.get('target')}); "
            if k in TOTAL_FACTORS:
                comp.at[idx, "weather_adj"] = float(comp.at[idx, "weather_adj"]) + float(v["coef"]) * val
        if abs(float(comp.at[idx, "weather_adj"])) > 1e-9:
            comp.at[idx, "weather_note"] = str(comp.at[idx, "weather_note"]) + f"; total {float(comp.at[idx, 'weather_adj']):+.1f} pts"
        q = qb_adj.get(r.game_id)
        if q and q["notes"]:
            comp.at[idx, "adj_home"] = float(comp.at[idx, "adj_home"]) + q["adj_home"]
            comp.at[idx, "injury_adj"] = q["adj_home"]
            if qbp.get("trial"):
                comp.at[idx, "shadow_margin_adj"] = float(comp.at[idx, "shadow_margin_adj"]) - q["adj_home"]
            comp.at[idx, "injury_notes"] = (f"QB adj {q['adj_home']:+.1f} pts (home view{', trial' if qbp.get('trial') else ''}): "
                                            + "; ".join(q["notes"]))
            if abs(q["adj_home"]) > 1e-9:
                comp.at[idx, "adj_notes"] = str(comp.at[idx, "adj_notes"]) + f"starting QB {q['adj_home']:+.2f} pts (home view); "
            txt.append("; ".join(q["notes"]))
        # NCAAF wind-against-the-favourite spread adjustment (adopted only if calibration says so; see weather_margin_backtest.py)
        wm = prm.get("weather_margin") or {}
        if sport == "ncaaf" and wm.get("adopted") and not wm.get("rolled_back") and not indoor.get(r.game_id):
            wv = float(getattr(r, "wind", 0) or 0)
            if wv > 0 and idx in comp.index:
                base_m = float(comp.at[idx, "ridge_home"]) - float(comp.at[idx, "ridge_away"]) + float(comp.at[idx, "adj_home"])
                a = float(wm.get("coef", 0.0)) * (1.0 if base_m > 0 else -1.0 if base_m < 0 else 0.0) * wv
                if abs(a) > 1e-9:
                    comp.at[idx, "adj_home"] = float(comp.at[idx, "adj_home"]) + a
                    comp.at[idx, "adj_notes"] = str(comp.at[idx, "adj_notes"]) + f"wind vs favourite {a:+.2f} pts (margin); "
                    comp.at[idx, "weather_note"] = str(comp.at[idx, "weather_note"]) + f"; spread {a:+.1f} pts (home view, wind, trial)"
                    if wm.get("trial", True):
                        comp.at[idx, "shadow_margin_adj"] = float(comp.at[idx, "shadow_margin_adj"]) - a
        pa = pos_adj.get(r.game_id)
        if pa and pa["notes"]:
            comp.at[idx, "shadow_margin_adj"] = float(comp.at[idx, "shadow_margin_adj"]) - pa["adj_home"]
            comp.at[idx, "adj_home"] = float(comp.at[idx, "adj_home"]) + pa["adj_home"]
            comp.at[idx, "injury_adj"] = float(comp.at[idx, "injury_adj"]) + pa["adj_home"]
            tag = "" if abs(pa["adj_home"]) > 1e-9 else f" [trial off, would be {pa['raw_home']:+.1f}]"
            prev = str(comp.at[idx, "injury_notes"] or "")
            comp.at[idx, "injury_notes"] = (prev + " / " if prev else "") + f"non-QB injury adj {pa['adj_home']:+.1f} pts (home view, trial){tag}: {pa['notes']}"
            if abs(pa["adj_home"]) > 1e-9:
                comp.at[idx, "adj_notes"] = str(comp.at[idx, "adj_notes"]) + f"non-QB injuries {pa['adj_home']:+.2f} pts (home view, trial); "
        info[r.game_id] = "; ".join(txt)
    # 2026-12-22 outdoor kickoff weather trial (betting_model/weather.py, Open-Meteo hourly forecast). The columns are
    # applied in model.finalize (trial_model.apply_weather_total_trial): the old total, which keeps the adopted
    # football weather factors, stays as the control.
    if sport in ("nfl", "ncaaf"):
        try:
            from . import weather as _wx
            gw = _wx.game_weather(sport, games)
            comp["wx_trial_adj"] = [float((gw.get(g) or {}).get("adj") or 0.0) for g in comp.game_id]
            comp["wx_trial_note"] = [str((gw.get(g) or {}).get("note") or "") for g in comp.game_id]
            for idx, g in zip(comp.index, comp.game_id):
                n = str((gw.get(g) or {}).get("note") or "")
                if n:
                    prev = str(comp.at[idx, "weather_note"] or "")
                    comp.at[idx, "weather_note"] = (prev + "; " + n) if prev else n
                    info[g] = (info.get(g, "") + "; " if info.get(g) else "") + n
        except Exception as e:
            print(f"outdoor weather trial skipped softly for {sport}: {e!r}")
    entries = []
    for r in comp.itertuples(index=False):
        notes = injury_notes(inj, r.away_name, usual_name.get(r.away_name)) + \
            injury_notes(inj, r.home_name, usual_name.get(r.home_name))
        entries.append({"sport": sport.upper(), "game": f"{r.away_name} at {r.home_name}", "notes": notes})
    return comp, entries, info


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
qb_starters = _shared_run(qb_starters)
football_factors = _shared_run(football_factors)
