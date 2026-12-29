"""NFL starting-QB value adjustment (added 2026-12-09).

Why: the team ratings know nothing about who plays QB. With Drake Maye out, locksAI had New England at 53% to beat
Minnesota while the market had about 33%.

How (everything public, ESPN):
1. QB value = adjusted net yards per dropback (ANY/A) from ESPN box scores of earlier games only:
       ANY/A = (pass yards + 20*TD - 45*INT - sack yards) / (attempts + sacks)
   Each season counts in full, the season before at half weight. Shrunk toward a below-average prior
   (PRIOR_ANYA, about what backups post) with PRIOR_DB prior dropbacks, so a QB with few snaps looks like a backup.
2. Usual starter = the QB who started most of the team's last USUAL_WINDOW games with data.
3. Backtest: the actual starter (most pass attempts). Live: the first QB on ESPN's depth chart who is not listed
   Out / Doubtful / Injured Reserve; a Questionable usual starter counts with weight (1 - 0.75 play chance).
4. Team delta (ANY/A) = value(expected starter) - baseline, where baseline = recency-weighted value of the team's
   recent starters (what its rating was built on; about 0 for a team with one steady starter). Game feature
   qb_value = home delta - away delta (home view). Points = coef * qb_value with the a-priori coef 2.5 pts per ANY/A
   (calibration.json nfl.qb_value; walk-forward test in nfl_qb_backtest.py), capped at MAX_ADJ points per team.
"""
from __future__ import annotations

import re
from collections import defaultdict, Counter

import pandas as pd

from .fetch import get_json

SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={gid}"
DEPTH = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{tid}/depthcharts"
PRIOR_ANYA = 4.6        # roughly backup-level ANY/A (league average is about 6.0)
PRIOR_DB = 150.0        # prior dropbacks
USUAL_WINDOW = 6
MAX_ADJ = 9.0           # points, per team
OUT_STATUSES = {"Out", "Doubtful", "Injured Reserve", "Suspension", "IR"}
PLAY_PROB = {"Questionable": 0.75}


def _int(x) -> int:
    try:
        return int(float(str(x)))
    except Exception:
        return 0


def passing_lines(j) -> dict:
    """team_id -> list of {id, name, att, num(ANY/A numerator), db(dropbacks)} from one finished game's summary."""
    out = {}
    for t in ((j or {}).get("boxscore") or {}).get("players", []):
        tid = str((t.get("team") or {}).get("id"))
        for st in t.get("statistics", []):
            if st.get("name") != "passing":
                continue
            keys = st.get("keys") or []
            rows = []
            for a in st.get("athletes", []):
                s = dict(zip(keys, a.get("stats") or []))
                try:
                    att = int(str(s.get("completions/passingAttempts", "0/0")).split("/")[1])
                except Exception:
                    att = 0
                sk = str(s.get("sacks-sackYardsLost", "0-0")).split("-")
                sacks, sy = _int(sk[0]), _int(sk[1]) if len(sk) > 1 else 0
                num = _int(s.get("passingYards")) + 20 * _int(s.get("passingTouchdowns")) - 45 * _int(s.get("interceptions")) - sy
                rows.append({"id": str((a.get("athlete") or {}).get("id")), "name": (a.get("athlete") or {}).get("displayName"),
                             "att": att, "num": float(num), "db": float(att + sacks)})
            out[tid] = rows
    return out


class QBBook:
    """Walk games in date order; state only from games already played."""

    def __init__(self):
        self.cur = defaultdict(lambda: [0.0, 0.0])     # qb id -> [num, db] this season
        self.prev = defaultdict(lambda: [0.0, 0.0])    # carried-over (half weight) earlier seasons
        self.names = {}
        self.recent = defaultdict(list)                # team id -> recent starter ids
        self.season = None

    def new_season(self, season):
        if self.season is not None and season != self.season:
            for k in set(self.cur) | set(self.prev):
                c, p = self.cur[k], self.prev[k]
                self.prev[k] = [0.5 * (c[0] + p[0]), 0.5 * (c[1] + p[1])]
            self.cur = defaultdict(lambda: [0.0, 0.0])
        self.season = season

    def value(self, qid) -> float:
        if not qid:
            return PRIOR_ANYA
        c, p = self.cur.get(qid, [0, 0]), self.prev.get(qid, [0, 0])
        num, db = c[0] + p[0], c[1] + p[1]
        return (num + PRIOR_ANYA * PRIOR_DB) / (db + PRIOR_DB)

    def dropbacks(self, qid) -> float:
        c, p = self.cur.get(qid, [0, 0]), self.prev.get(qid, [0, 0])
        return c[1] + p[1]

    def usual(self, tid):
        r = self.recent.get(str(tid)) or []
        if not r:
            return None
        c = Counter(r[-USUAL_WINDOW:])
        best = max(c.values())
        for q in reversed(r[-USUAL_WINDOW:]):      # ties -> most recent
            if c[q] == best:
                return q

    def baseline(self, tid, half_games: float = 6.0, n: int = 10) -> float | None:
        """Recency-weighted value of the team's recent starters: the QB level its rating was built on."""
        r = (self.recent.get(str(tid)) or [])[-n:]
        if not r:
            return None
        w = [0.5 ** ((len(r) - 1 - i) / half_games) for i in range(len(r))]
        return sum(wi * self.value(q) for wi, q in zip(w, r)) / sum(w)

    def update(self, tid, rows):
        if not rows:
            return
        starter = max(rows, key=lambda x: x["att"])
        for x in rows:
            self.cur[x["id"]][0] += x["num"]
            self.cur[x["id"]][1] += x["db"]
            self.names[x["id"]] = x["name"]
        self.recent[str(tid)].append(starter["id"])


def summaries(games: pd.DataFrame) -> dict:
    """game_id -> passing_lines for completed games (ESPN summary cache shared with football.qb_starters)."""
    from concurrent.futures import ThreadPoolExecutor
    done = games[games.completed]

    def one(gid):
        return gid, passing_lines(get_json(SUMMARY.format(gid=gid), "espn_nfl_summary_final", max_age_s=None,
                                           source="ESPN nfl summary (starting QB)"))
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, list(done.game_id)))


def build_book(games: pd.DataFrame, lines: dict, before=None) -> QBBook:
    """QBBook from completed games (optionally only those starting before `before`, a UTC timestamp)."""
    b = QBBook()
    g = games[games.completed].sort_values("start_utc")
    for r in g.itertuples(index=False):
        if before is not None and pd.Timestamp(r.start_utc) >= before:
            break
        b.new_season(r.season)
        st = lines.get(r.game_id, {})
        for side in ("home", "away"):
            b.update(getattr(r, f"{side}_id"), st.get(str(getattr(r, f"{side}_id"))))
    return b


def backtest_table(games: pd.DataFrame, lines: dict) -> pd.DataFrame:
    """Per completed game (walk-forward): home/away usual + actual starter values and qb_value (home view)."""
    b = QBBook()
    rows = []
    for r in games[games.completed].sort_values("start_utc").itertuples(index=False):
        b.new_season(r.season)
        st = lines.get(r.game_id, {})
        rec = {"game_id": r.game_id}
        for side in ("home", "away"):
            tid = str(getattr(r, f"{side}_id"))
            u = b.usual(tid)
            act = max(st[tid], key=lambda x: x["att"])["id"] if st.get(tid) else None
            d = d2 = 0.0
            if u and act and act != u:
                d = b.value(act) - b.value(u)
            base = b.baseline(tid)
            if base is not None and act:
                d2 = b.value(act) - base
            rec[f"{side}_qb_delta"], rec[f"{side}_qb_delta_base"] = d, d2
            rec[f"{side}_qb_delta_hyb"] = d2 if (u and act and act != u) else 0.0
            rec[f"{side}_usual"], rec[f"{side}_actual"] = u, act
        rec["qb_value_usual"] = rec["home_qb_delta"] - rec["away_qb_delta"]
        rec["qb_value"] = rec["home_qb_delta_base"] - rec["away_qb_delta_base"]           # live version
        rec["qb_value_change_only"] = rec["home_qb_delta_hyb"] - rec["away_qb_delta_hyb"]
        rows.append(rec)
        for side in ("home", "away"):
            b.update(getattr(r, f"{side}_id"), st.get(str(getattr(r, f"{side}_id"))))
    return pd.DataFrame(rows)


def _athlete_id(a: dict) -> str | None:
    if a.get("id"):
        return str(a["id"])
    for l in a.get("links") or []:
        m = re.search(r"/id/(\d+)", l.get("href", ""))
        if m:
            return m.group(1)
    return None


def team_report(inj: dict, team_name: str) -> dict:
    """{athlete id: (name, status)} for QBs on ESPN's injury report for one team."""
    out = {}
    for t in (inj or {}).get("injuries", []):
        if t.get("displayName") != team_name:
            continue
        for i in t.get("injuries", []):
            a = i.get("athlete") or {}
            if ((a.get("position") or {}).get("abbreviation") or "").upper() != "QB":
                continue
            aid = _athlete_id(a)
            if aid:
                out[aid] = (a.get("displayName"), i.get("status", ""))
    return out


def depth_qbs(tid) -> list[tuple[str, str]]:
    """[(athlete id, name)] in ESPN depth-chart order (cached 3 hours); [] when unavailable."""
    j = get_json(DEPTH.format(tid=tid), "espn_nfl_depth", max_age_s=3 * 3600, source="ESPN nfl depth chart") or {}
    for dc in j.get("depthchart", []):
        pos = (dc.get("positions") or {}).get("qb")
        if pos:
            return [(str(a.get("id")), a.get("displayName")) for a in pos.get("athletes", []) if a.get("id")]
    return []


def live_team(book: QBBook, tid, team_name: str, inj: dict, depth: list | None = None) -> dict:
    """Expected QB situation for one team's next game. delta (ANY/A) = expected starter value minus the team's
    recent-starter baseline; with a Questionable usual starter it is the play-chance-weighted mix. weight is kept for
    the notes (share of the game expected from the backup)."""
    u = book.usual(tid)
    rep = team_report(inj, team_name)
    depth = depth if depth is not None else depth_qbs(tid)
    base = book.baseline(tid)
    res = {"usual": u, "usual_name": book.names.get(u), "expected": u, "expected_name": book.names.get(u),
           "delta": 0.0, "weight": 0.0, "baseline": base, "note": ""}
    if not u or base is None:
        return res
    ust = rep.get(u, (None, ""))[1]
    healthy = [(q, n) for q, n in depth if rep.get(q, (None, ""))[1] not in OUT_STATUSES]
    alt = next(((q, n) for q, n in healthy if q != u), None)
    if ust in OUT_STATUSES:
        weight = 1.0
    elif ust in PLAY_PROB:
        weight = 1.0 - PLAY_PROB[ust]
    else:
        # Depth-chart order alone is NOT used (Dec 14 2026): ESPN depth charts lag (Colts still listed Daniel Jones first
        # after he was replaced; Cardinals listed a third-stringer first), and the backtest judges actual starters only.
        weight = 0.0
    aid, aname = alt if (alt and weight) else (None, None)
    v_alt = book.value(aid) if weight else book.value(u)
    delta = (1 - weight) * book.value(u) + weight * v_alt - base
    res.update({"expected": aid if weight == 1 else u, "expected_name": (aname or "a backup") if weight == 1 else book.names.get(u),
                "delta": delta, "weight": weight})
    if weight:
        res["note"] = (f"QB {book.names.get(u) or 'usual starter'} {(ust or 'listed').lower()}, expected starter "
                       f"{aname or 'a backup'} (passing value {v_alt:.1f} vs recent-starter level {base:.1f} adj. net yds/dropback)")
    elif abs(delta) >= 0.2:
        res["note"] = (f"QB {book.names.get(u)} starting (passing value {book.value(u):.1f} vs recent-starter level "
                       f"{base:.1f}: the team rating was partly built with other QBs)")
    return res


def live_adjustments(games: pd.DataFrame, comp: pd.DataFrame, inj: dict, prm_qb: dict, lines: dict | None = None,
                     depth_fn=depth_qbs) -> dict:
    """{game_id: {"adj_home": points (home view), "notes": [..], "home": team dict, "away": team dict}} for comp's
    scheduled NFL games. adj_home is 0 unless calibration.json nfl.qb_value is adopted (the notes are kept either way)."""
    coef = float(prm_qb.get("coef", 0.0)) if prm_qb.get("adopted") else 0.0
    cap = float(prm_qb.get("max_adj", MAX_ADJ))
    lines = summaries(games) if lines is None else lines
    first = pd.Timestamp(comp.start_utc.min()) if "start_utc" in comp and len(comp) else None
    book = build_book(games, lines, before=first)
    out = {}
    for r in comp.itertuples(index=False):
        sides = {}
        for side in ("home", "away"):
            try:
                sides[side] = live_team(book, getattr(r, f"{side}_id"), getattr(r, f"{side}_name"), inj,
                                        depth_fn(getattr(r, f"{side}_id")))
            except Exception:
                sides[side] = {"delta": 0.0, "weight": 0.0, "note": ""}
        pts = {sd: max(-cap, min(cap, coef * v["delta"] * v["weight"])) for sd, v in sides.items()}
        adj = pts["home"] - pts["away"]
        notes = []
        for sd in ("away", "home"):
            v = sides[sd]
            if v.get("note"):
                w = f", {v['weight']:.0%} weight" if 0 < v["weight"] < 1 else ""
                notes.append(f"{getattr(r, f'{sd}_name')}: {v['note']}{w}; {pts[sd]:+.1f} pts")
        out[r.game_id] = {"adj_home": adj, "notes": notes, "home": sides["home"], "away": sides["away"]}
    return out


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
summaries = _shared_run(summaries)
