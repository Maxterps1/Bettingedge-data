"""NCAAB ratings backup for when BartTorvik T-Rank (super_sked.json) refuses or fails (added 2026-12-21).

Primary: BartTorvik T-Rank game predictions (data.trank_predictions). When the current season's file cannot be
refreshed and the saved copy is more than STALE_H hours old (or missing), upcoming games whose T-Rank margin is
missing or stale get a backup margin from free public ratings:
  * ESPN BPI team ratings (site.web.api.espn.com powerindex; BPI = expected margin per 70 possessions vs average on a
    neutral court), matched to ESPN games by team id
  * Haslametrics (haslametrics.com/ratings.xml: adjusted offensive / defensive efficiency and tempo)
  * NCAA NET rankings (ncaa.com NET page; rank only, used last, mapped to a margin with a fitted curve)
The backup is the average of ESPN BPI and Haslametrics when both have both teams (closest to T-Rank on the live slate,
RMSE about 2.3 points on Dec 21-22 games), else whichever is available, else NET. Completed games are never changed
(their pre-game T-Rank snapshots stay as they were). State for health.json: data_cache/ncaab_backup.json.
"""
from __future__ import annotations

import gzip
import html
import json
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from .config import CACHE

BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/124.0 Safari/537.36",
              "Accept": "text/html,application/json,application/xml;q=0.9,*/*;q=0.8", "Accept-Language": "en-US,en;q=0.9"}
BPI_URL = ("https://site.web.api.espn.com/apis/fitt/v3/sports/basketball/mens-college-basketball/powerindex"
           "?region=us&lang=en&limit=400")
HASLA_URL = "https://www.haslametrics.com/ratings.xml"
NET_URL = "https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings"
STATE = CACHE / "ncaab_backup.json"
STALE_H = 18.0          # a saved T-Rank copy older than this is treated as stale when BartTorvik fails
HCA = 3.0               # home-court margin for BPI / NET backups (Haslametrics publishes its own)
NET_PER_RANK = 0.11     # points of margin per NET rank difference (rough; NET is the last resort)


def _fetch(url: str, ns: str, max_age_s: float, source: str):
    """GET with browser headers and a small cache; returns (text or None, fresh: bool)."""
    from .fetch import FAILURES, SUCCESSES, _cache_path, host_down, note_host
    p = _cache_path(url, ns).with_suffix(".txt.gz")
    if p.exists() and time.time() - p.stat().st_mtime < max_age_s:
        with gzip.open(p, "rt") as f:
            return f.read(), True
    err = None
    for attempt in range(3):
        if host_down(url):
            err = "skipped: host did not answer earlier in this run"
            break
        try:
            r = requests.get(url, headers=BROWSER_UA, timeout=25)
            note_host(url, False)
            if r.status_code == 200 and len(r.text) > 500:
                with gzip.open(p, "wt") as f:
                    f.write(r.text)
                SUCCESSES[source] = SUCCESSES.get(source, 0) + 1
                return r.text, True
            err = f"HTTP {r.status_code}"
        except Exception as e:
            err = repr(e)[:80]
            note_host(url, True)
        time.sleep(2.0 * (attempt + 1))    # backoff (403s from these sites are usually brief)
    FAILURES.append({"source": source, "url": url, "error": err})
    if p.exists():
        with gzip.open(p, "rt") as f:
            return f.read(), False
    return None, False


def barttorvik_status(season_year: int = 2027) -> dict:
    """{'fresh': bool, 'age_h': float|None}: fresh = saved copy younger than T-Rank's 3 h refresh window."""
    from .fetch import _cache_path
    p = _cache_path(f"https://barttorvik.com/{season_year}_super_sked.json", "barttorvik")
    if not p.exists():
        return {"fresh": False, "age_h": None}
    age_h = (time.time() - p.stat().st_mtime) / 3600
    return {"fresh": age_h < 3.0, "age_h": round(age_h, 2)}


def fetch_barttorvik(season_year: int = 2027):
    """super_sked JSON with browser headers and backoff on 403/5xx; stale cache if all tries fail (like get_json)."""
    from .fetch import FAILURES, SUCCESSES, _cache_path
    url = f"https://barttorvik.com/{season_year}_super_sked.json"
    p = _cache_path(url, "barttorvik")
    if p.exists() and time.time() - p.stat().st_mtime < 3 * 3600:
        with gzip.open(p, "rt") as f:
            return json.load(f)
    err = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=BROWSER_UA, timeout=40)
            if r.status_code == 200 and r.text.lstrip().startswith("["):
                data = r.json()
                with gzip.open(p, "wt") as f:
                    json.dump(data, f)
                SUCCESSES["BartTorvik super_sked"] = SUCCESSES.get("BartTorvik super_sked", 0) + 1
                return data
            err = f"HTTP {r.status_code}" + (", schedule file not served" if r.status_code == 403 else "")
        except Exception as e:
            err = repr(e)[:80]
        time.sleep(3.0 * (attempt + 1))
    FAILURES.append({"source": "BartTorvik super_sked", "url": url, "error": err})
    if p.exists():
        with gzip.open(p, "rt") as f:
            return json.load(f)
    return None


def espn_bpi() -> dict:
    """{espn team id: BPI} for all D1 teams."""
    txt, _ = _fetch(BPI_URL, "espn_bpi", 6 * 3600, "ESPN BPI team ratings")
    out = {}
    try:
        for t in json.loads(txt or "{}").get("teams", []):
            cat = [c for c in t.get("categories", []) if c.get("name") == "bpi"]
            if cat and cat[0].get("values") and cat[0]["values"][0] is not None:
                out[str(t["team"]["id"])] = float(cat[0]["values"][0])
    except Exception:
        return {}
    return out


_EXP = {"abil": "abilene", "cent": "central", "so": "southern", "e": "eastern", "w": "western", "n": "northern",
        "g": "george", "fair": "fairleigh", "mt": "mount", "coast": "coastal"}
# normalized ESPN / BPI names -> normalized Haslametrics names, where the abbreviation rules are not enough
_HASLA_ALIAS = {
    "grambling": "grambling st", "app st": "appalachian st", "east carolina": "e carolina", "james madison": "j madison",
    "southeast missouri st": "se missouri st", "louisiana tech": "la tech", "south florida": "s florida",
    "rhode island": "uri", "california baptist": "cal baptist", "ca baptist": "cal baptist",
    "saint josephs": "st joes", "south carolina upstate": "usc upstate", "sc upstate": "usc upstate",
    "seattle u": "seattle", "ualbany": "albany", "tennessee tech": "tenn tech", "cal st bakersfield": "csu bakersfield",
    "bakersfield": "csu bakersfield", "purdue fort wayne": "fort wayne", "purdue fw": "fort wayne",
    "tarleton st": "tarleton", "central connecticut": "central conn st", "c connecticut": "central conn st",
    "south carolina st": "s carolina st", "sc st": "s carolina st", "lsu new orleans": "new orleans",
    "lsu n orleans": "new orleans", "cal st fullerton": "csu fullerton", "fullerton": "csu fullerton",
    "prairie view aandm": "pv aandm", "prairie view": "pv aandm", "maryland eastern shore": "md e shore",
    "md eastern": "md e shore", "unc greensboro": "unc greensboro",
}


def _key(name: str) -> str:
    from .data import _norm
    n = unicodedata.normalize("NFKD", str(name).replace("\u2019", "'")).encode("ascii", "ignore").decode()
    return " ".join(_EXP.get(w, w) for w in _norm(n).split())


def haslametrics() -> dict:
    """{'teams': {normalized name: {oe, de, u}}, 'lg_e', 'lg_u', 'ha', 'date'} from ratings.xml."""
    txt, _ = _fetch(HASLA_URL, "haslametrics", 6 * 3600, "Haslametrics ratings")
    try:
        root = ET.fromstring(txt or "")
    except Exception:
        return {}
    teams = {}
    for c in root:
        if c.tag == "mr":
            a = c.attrib
            try:
                teams[_key(a["t"])] = {"oe": float(a["oe"]), "de": float(a["de"]),
                                      "u": (float(a["ou"]) + float(a["du"])) / 2}
            except (KeyError, ValueError):
                continue
    avg = next((c.attrib for c in root if c.tag == "av"), {})
    ha = next((c.attrib for c in root if c.tag == "ha"), {})
    d = next((c.attrib.get("md") for c in root if c.tag == "dt"), "")
    if not teams:
        return {}
    return {"teams": teams, "lg_e": float(avg.get("e", 107.9)), "lg_u": float(avg.get("u", 67.5)),
            "ha": float(ha.get("e", 3.5)), "date": d}


def ncaa_net() -> dict:
    """{normalized school: NET rank} from ncaa.com."""
    txt, _ = _fetch(NET_URL, "ncaa_net", 12 * 3600, "NCAA NET rankings")
    out = {}
    for row in re.findall(r"<tr>\s*(.*?)</tr>", txt or "", re.S):
        tds = [html.unescape(re.sub("<[^>]+>", "", t)).strip() for t in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(tds) >= 2 and tds[0].isdigit():
            out[_key(tds[1])] = int(tds[0])
    return out


def _hasla_team(H: dict, names: list[str]):
    for nm in names:
        k = _key(nm)
        k = _HASLA_ALIAS.get(k, k)
        if k in H:
            return H[k]
    return None


def backup_margins(games: pd.DataFrame) -> pd.DataFrame:
    """Columns backup_margin_home, backup_source for the given NCAAB games (NaN when no backup covers both teams)."""
    bpi = espn_bpi()
    hm = haslametrics()
    out_m, out_s = [], []
    net = None
    H = hm.get("teams", {}) if hm else {}
    for r in games.itertuples(index=False):
        neutral = bool(getattr(r, "neutral", False))
        pace = hm.get("lg_u", 67.5) if hm else 67.5
        mb = np.nan
        hb, ab = bpi.get(str(r.home_id)), bpi.get(str(r.away_id))
        if hb is not None and ab is not None:
            mb = (hb - ab) * pace / 70.0 + (0 if neutral else HCA)
        mh = np.nan
        if H:
            th = _hasla_team(H, [r.home, getattr(r, "home_name", "")])
            ta = _hasla_team(H, [r.away, getattr(r, "away_name", "")])
            if th and ta:
                p = (th["u"] + ta["u"]) / 2
                eh = th["oe"] + ta["de"] - hm["lg_e"]
                ea = ta["oe"] + th["de"] - hm["lg_e"]
                mh = p * (eh - ea) / 100 + (0 if neutral else hm["ha"])
        if not np.isnan(mb) and not np.isnan(mh):
            out_m.append((mb + mh) / 2)
            out_s.append("ESPN BPI + Haslametrics")
        elif not np.isnan(mb):
            out_m.append(mb)
            out_s.append("ESPN BPI")
        elif not np.isnan(mh):
            out_m.append(mh)
            out_s.append("Haslametrics")
        else:
            if net is None:
                net = ncaa_net()
            nh = next((net[_key(x)] for x in (r.home, getattr(r, "home_name", "")) if _key(x) in net), None)
            na = next((net[_key(x)] for x in (r.away, getattr(r, "away_name", "")) if _key(x) in net), None)
            if nh is not None and na is not None:
                out_m.append((na - nh) * NET_PER_RANK + (0 if neutral else HCA))
                out_s.append("NCAA NET")
            else:
                out_m.append(np.nan)
                out_s.append("")
    return pd.DataFrame({"backup_margin_home": out_m, "backup_source": out_s}, index=games.index)


def backup_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def _save_state(info: dict) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(info, indent=1))
    except Exception:
        pass


def apply_backup(games: pd.DataFrame, today: str, season_year: int = 2027) -> pd.DataFrame:
    """Fill trank_margin_home for upcoming games from the backup ratings when T-Rank is unavailable or stale."""
    st = barttorvik_status(season_year)
    if games.empty or "trank_margin_home" not in games:
        return games
    up = (~games.completed.astype(bool)) & (games.date >= today)
    missing = up & pd.to_numeric(games.trank_margin_home, errors="coerce").isna()
    stale = (not st["fresh"]) and (st["age_h"] is None or st["age_h"] > STALE_H)
    if not stale and not missing.any():
        _save_state({"active": False, "built_at": time.time(), "barttorvik": st})
        return games
    if not stale and missing.sum() <= 0.1 * max(int(up.sum()), 1):
        # T-Rank is current; a few unmatched games are name mismatches, not an outage
        _save_state({"active": False, "built_at": time.time(), "barttorvik": st})
        return games
    target = up if stale else missing
    b = backup_margins(games[target])
    ok = b.backup_margin_home.notna()
    games = games.copy()
    games.loc[b.index[ok], "trank_margin_home"] = b.backup_margin_home[ok].round(2)
    srcs = [x for x in ("ESPN BPI", "Haslametrics", "NCAA NET") if b.backup_source[ok].str.contains(x).any()]
    why = ("saved T-Rank copy is stale" if stale else "T-Rank had no prediction")
    _save_state({"active": bool(ok.any()), "built_at": time.time(), "barttorvik": st, "games": int(ok.sum()),
                 "sources": srcs,
                 "note": (f"Backup ratings active: {' + '.join(srcs)} supplied NCAAB game margins for {int(ok.sum())} "
                          f"upcoming games because BartTorvik did not respond and its {why}") if ok.any() else
                         "BartTorvik unavailable and the backup ratings could not be loaded"})
    return games


# ----------------------------------------------------------------------- 3-source rating blend trial (2026-12-21)
THREE_SOURCE_WEIGHTS = {"trank": 0.50, "bpi": 0.25, "hasla": 0.25}


# Dec 22 2026: KenPom joins the blend when its ratings are available (logged in on the box). Without KenPom the
# original 50/25/25 weights are kept exactly, so GitHub Actions runs (no KenPom login) behave as before.
FOUR_SOURCE_WEIGHTS = {"kenpom": 0.35, "trank": 0.35, "bpi": 0.15, "hasla": 0.15}
KP_HCA = 3.2
# normalized ESPN location / display name -> normalized KenPom team name (checked on all 365 D-I teams, Dec 22 2026)
_KP_ALIAS = {
    "american university": "american", "app st": "appalachian st", "cal st northridge": "csun",
    "california baptist": "cal baptist", "ca baptist": "cal baptist", "florida international": "fiu",
    "grambling": "grambling st", "iu indianapolis": "iu indy", "long island university": "liu",
    "loyola maryland": "loyola md", "miami": "miami fl", "ole miss": "mississippi", "omaha": "nebraska omaha",
    "pennsylvania": "penn", "queens university": "queens", "se louisiana": "southeastern louisiana",
    "siu edwardsville": "siue", "sam houston": "sam houston st", "seattle u": "seattle",
    "south carolina upstate": "usc upstate", "sc upstate": "usc upstate",
    "southeast missouri st": "southeast missouri", "texas aandm corpus christi": "texas aandm corpus chris",
    "ualbany": "albany", "uconn": "connecticut", "uic": "illinois chicago", "ul monroe": "louisiana monroe",
    "ut martin": "tennessee martin", "unc": "north carolina", "nc state": "n c state",
}


def kenpom_index(teams: dict | None = None) -> dict:
    """{normalized KenPom name: rating record}; loads (cached, 12 h TTL) KenPom ratings when teams is None."""
    if teams is None:
        try:
            from . import kenpom
            teams = kenpom.load_ratings()
        except Exception:
            teams = {}
    return {_key(k): v for k, v in (teams or {}).items()}


def _kp_team(K: dict, names: list):
    for nm in names:
        k = _key(nm)
        k = _KP_ALIAS.get(k, k)
        if k in K:
            return K[k]
    return None


def three_source_margins(games: pd.DataFrame, bpi: dict | None = None, hm: dict | None = None,
                        kenpom: dict | None = None) -> pd.DataFrame:
    """NCAAB home margin blend. Without KenPom: BartTorvik (50%) + ESPN BPI (25%) + Haslametrics (25%).
    With KenPom ratings: KenPom (35%) + BartTorvik (35%) + ESPN BPI (15%) + Haslametrics (15%).
    Weights are normalized over whichever sources are available for each game; when only BartTorvik exists,
    blend_delta is 0.0. Pass kenpom={} to disable KenPom. Returns blend_margin_home, blend_delta, blend_sources."""
    if games is None or games.empty:
        return pd.DataFrame(columns=["blend_margin_home", "blend_delta", "blend_sources"])
    if bpi is None:
        try:
            bpi = espn_bpi()
        except Exception:
            bpi = {}
    if hm is None:
        try:
            hm = haslametrics()
        except Exception:
            hm = {}
    H = hm.get("teams", {}) if hm else {}
    K = kenpom_index(kenpom)
    klg = None
    if K:
        from .kenpom import league_averages
        klg = league_averages(K)
    W = FOUR_SOURCE_WEIGHTS if K else THREE_SOURCE_WEIGHTS
    out_m, out_d, out_s = [], [], []
    for r in games.itertuples(index=False):
        neutral = bool(getattr(r, "neutral", False))
        pace = hm.get("lg_u", 67.5) if hm else 67.5
        tr = getattr(r, "trank_margin_home", np.nan)
        try:
            mt = float(tr)
            if not np.isfinite(mt):
                mt = np.nan
        except (TypeError, ValueError):
            mt = np.nan
        mb = np.nan
        hb, ab = bpi.get(str(getattr(r, "home_id", ""))), bpi.get(str(getattr(r, "away_id", "")))
        if hb is not None and ab is not None:
            mb = (hb - ab) * pace / 70.0 + (0 if neutral else HCA)
        mh = np.nan
        if H:
            th = _hasla_team(H, [getattr(r, "home", ""), getattr(r, "home_name", "")])
            ta = _hasla_team(H, [getattr(r, "away", ""), getattr(r, "away_name", "")])
            if th and ta:
                p = (th["u"] + ta["u"]) / 2
                eh = th["oe"] + ta["de"] - hm["lg_e"]
                ea = ta["oe"] + th["de"] - hm["lg_e"]
                mh = p * (eh - ea) / 100 + (0 if neutral else hm["ha"])
        avail = []
        if K:
            kh = _kp_team(K, [getattr(r, "home", ""), getattr(r, "home_name", "")])
            ka = _kp_team(K, [getattr(r, "away", ""), getattr(r, "away_name", "")])
            if kh and ka:
                from .kenpom import project_margin
                avail.append(("KenPom", project_margin(kh, ka, klg, neutral, KP_HCA), W["kenpom"]))
        if not np.isnan(mt):
            avail.append(("BartTorvik", mt, W["trank"]))
        if not np.isnan(mb):
            avail.append(("ESPN BPI", mb, W["bpi"]))
        if not np.isnan(mh):
            avail.append(("Haslametrics", mh, W["hasla"]))
        if not avail:
            out_m.append(np.nan)
            out_d.append(0.0)
            out_s.append("")
            continue
        wsum = sum(w for _, _, w in avail)
        blend = sum(val * w for _, val, w in avail) / wsum
        delta = (blend - mt) if not np.isnan(mt) else 0.0
        out_m.append(round(float(blend), 3))
        out_d.append(round(float(delta), 3))
        out_s.append(" + ".join(nm for nm, _, _ in avail))
    return pd.DataFrame({"blend_margin_home": out_m, "blend_delta": out_d, "blend_sources": out_s}, index=games.index)


# ----------------------------------------------------------------------- NCAAB totals blend trial (2026-12-22)
TOTAL_WEIGHTS_KP = {"kenpom": 0.35, "trank": 0.35, "hasla": 0.30}


def totals_blend(games: pd.DataFrame, hm: dict | None = None, kenpom: dict | None = None) -> pd.DataFrame:
    """NCAAB total blend from KenPom AdjO/AdjD/AdjT (35%), BartTorvik T-Rank total (35%) and Haslametrics (30%).
    Only active when KenPom ratings are available; otherwise blend_total_delta is 0 (control unchanged).
    Weights are normalized over the sources available for each game. Returns blend_total, blend_total_delta,
    blend_total_sources."""
    cols = ["blend_total", "blend_total_delta", "blend_total_sources"]
    if games is None or games.empty:
        return pd.DataFrame(columns=cols)
    K = kenpom_index(kenpom)
    if not K:
        return pd.DataFrame({"blend_total": np.nan, "blend_total_delta": 0.0, "blend_total_sources": ""}, index=games.index)
    from .kenpom import league_averages, project_total
    klg = league_averages(K)
    if hm is None:
        try:
            hm = haslametrics()
        except Exception:
            hm = {}
    H = hm.get("teams", {}) if hm else {}
    out_t, out_d, out_s = [], [], []
    for r in games.itertuples(index=False):
        avail = []
        kh = _kp_team(K, [getattr(r, "home", ""), getattr(r, "home_name", "")])
        ka = _kp_team(K, [getattr(r, "away", ""), getattr(r, "away_name", "")])
        if kh and ka:
            avail.append(("KenPom", project_total(kh, ka, klg), TOTAL_WEIGHTS_KP["kenpom"]))
        try:
            tt = float(getattr(r, "trank_total", np.nan))
            if np.isfinite(tt) and tt > 0:
                avail.append(("BartTorvik", tt, TOTAL_WEIGHTS_KP["trank"]))
        except (TypeError, ValueError):
            pass
        if H:
            th = _hasla_team(H, [getattr(r, "home", ""), getattr(r, "home_name", "")])
            ta = _hasla_team(H, [getattr(r, "away", ""), getattr(r, "away_name", "")])
            if th and ta:
                p = (th["u"] + ta["u"]) / 2
                eh = th["oe"] + ta["de"] - hm["lg_e"]
                ea = ta["oe"] + th["de"] - hm["lg_e"]
                avail.append(("Haslametrics", p * (eh + ea) / 100, TOTAL_WEIGHTS_KP["hasla"]))
        base = getattr(r, "proj_total", np.nan)
        try:
            base = float(base)
        except (TypeError, ValueError):
            base = np.nan
        if not avail:
            out_t.append(np.nan)
            out_d.append(0.0)
            out_s.append("")
            continue
        wsum = sum(w for _, _, w in avail)
        blend = sum(v * w for _, v, w in avail) / wsum
        out_t.append(round(float(blend), 3))
        out_d.append(round(float(blend - base), 3))
        out_s.append(" + ".join(n for n, _, _ in avail))
    return pd.DataFrame({"blend_total": out_t, "blend_total_delta": out_d, "blend_total_sources": out_s},
                        index=games.index)
