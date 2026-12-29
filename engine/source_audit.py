#!/usr/bin/env python3
"""Audit every data source: does it answer, how fast, how fresh, how much does it cover. Then:
  * merges the results into history/source_status.json (the state health.json is built from)
  * writes reports/source_audit_<date>.md/.json
  * writes odds_check.json (multi-book / multi-source line and split cross-check) and refreshes the `sources` list
    in health.json in the data repo (other health.json fields are left as they are). Never runs git.

  python source_audit.py [--date 2026-12-03] [--repo /workspace/bettingedge-data-repo] [--no-write]
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from betting_model import fanduel, health, nba_official, nba_stats, source_merge
from betting_model.actionnetwork import BOOKS
from betting_model.config import REPORTS
from betting_model.fetch import FAILURES, SUCCESSES


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)

PT = ZoneInfo("America/Los_Angeles")
UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)"}


def probe(url, headers=None, timeout=25):
    t = time.time()
    try:
        r = requests.get(url, headers=headers or UA, timeout=timeout)
        return r, round(time.time() - t, 2), ""
    except Exception as e:
        return None, round(time.time() - t, 2), repr(e)[:80]


def _moneypuck_last(text: str, ignore_after: str | None = None) -> str:
    lines = (text or "").splitlines()
    if not lines:
        return ""
    header = lines[0].split(",")
    if "gameDate" not in header:
        return ""
    i = header.index("gameDate")
    days = set()
    for line in lines[1:]:
        cols = line.split(",", i + 1)
        if len(cols) > i:
            day = cols[i]
            if len(day) == 8 and day.isdigit() and (ignore_after is None or day <= ignore_after):
                days.add(day)
    return max(days, default="")


def moneypuck_detail(boston_text: str) -> str:
    import gzip
    from betting_model import moneypuck
    from betting_model.fetch import _cache_path

    today = dt.datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    boston = _moneypuck_last(boston_text, today)
    latest = boston
    saved_latest = ""
    count = 0
    for team in moneypuck.TEAMS:
        url = moneypuck.URL.format(kind="regular", team=team)
        p = _cache_path(url, "moneypuck").with_suffix(".txt.gz")
        try:
            with gzip.open(p, "rt") as f:
                day = _moneypuck_last(f.read(), today)
        except (OSError, EOFError, UnicodeError):
            continue
        if day:
            count += 1
            saved_latest = max(saved_latest, day)
    latest = max(latest, saved_latest)
    if not latest:
        return ""
    if count:
        text = f"latest game across teams {latest}; saved data for {count} teams through {saved_latest}"
    else:
        text = f"latest game in Boston file {latest}; no saved data for other teams"
    if boston and boston != latest:
        text += f"; Boston's latest game {boston}"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(PT).date().isoformat())
    ap.add_argument("--repo", default=__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    d = dt.date.fromisoformat(a.date)
    res = []

    def add(name, label, used_for, sports, bets, ok, latency, detail):
        res.append({"source": name, "label": label, "used_for": used_for, "sports": sports, "bet_types": bets,
                    "ok": bool(ok), "latency_s": latency, "detail": detail})
        (SUCCESSES.__setitem__(label, SUCCESSES.get(label, 0) + 1) if ok
         else FAILURES.append({"source": label, "url": "", "error": detail[:80]}))

    # ESPN scoreboards and injuries
    espn_games = {}     # sport -> ESPN game count today (None = ESPN failed); tells "no games today" from an outage
    for sp, path in source_merge.ESPN_PATH.items():
        r, lat, err = probe(f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard?dates={d:%Y%m%d}"
                            + source_merge.ESPN_EXTRA.get(sp, ""))
        ev = r.json().get("events", []) if r is not None and r.status_code == 200 else []
        odds = sum(1 for e in ev if e["competitions"][0].get("odds"))
        espn_games[sp] = len(ev) if r is not None and r.status_code == 200 else None
        add("ESPN scoreboard", "ESPN scoreboard", "schedule, scores, DraftKings line", sp.upper(), "spread, total, moneyline",
            r is not None and r.status_code == 200, lat, err or f"{len(ev)} games, {odds} with odds")
    for sp in ("nba", "nhl", "nfl", "ncaaf"):
        r, lat, err = probe(f"https://site.api.espn.com/apis/site/v2/sports/{source_merge.ESPN_PATH[sp]}/injuries")
        ok = r is not None and r.status_code == 200
        j = r.json() if ok else {}
        n = sum(len(t.get("injuries", [])) for t in j.get("injuries", []))
        add("ESPN injuries", "ESPN injuries", "injury report", sp.upper(), "injuries", ok and n > 0, lat,
            err or f"{n} players listed, feed time {j.get('timestamp', '?')}")
    r, lat, err = probe(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={(d - dt.timedelta(days=1)):%Y%m%d}")
    ev = r.json().get("events", []) if r is not None and r.status_code == 200 else []
    if ev:
        r, lat, err = probe(f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={ev[0]['id']}")
        ok = r is not None and r.status_code == 200 and bool(r.json().get("boxscore", {}).get("players"))
        add("ESPN game summaries", "ESPN summary box score", "box scores (player minutes), goalie stats, BPI",
            "NBA, NHL, NCAAB", "injuries, props", ok, lat, err or ("box score present" if ok else "no box score"))
    r, lat, err = probe("https://bettingedge.grok.me/")
    add("bettingedge.grok.me", "bettingedge site", "the user's site (read-only cross-check)", "all", "",
        r is not None and r.status_code == 200, lat, err or f"HTTP {r.status_code}")
    # Action Network
    for sp, extra in (("nba", ""), ("nhl", ""), ("ncaab", "&division=D1"), ("nfl", ""), ("ncaaf", "&division=FBS")):
        dd = f"&date={d:%Y%m%d}" if sp not in ("nfl", "ncaaf") else ""   # football: date is ignored (current week)
        r, lat, err = probe(f"https://api.actionnetwork.com/web/v2/scoreboard/{sp}?bookIds={','.join(map(str, BOOKS))}{dd}&periods=event{extra}")
        ok = r is not None and r.status_code == 200
        g = r.json().get("games", []) if ok else []
        cz = sum(1 for x in g if (x.get("markets") or {}).get("123", {}).get("event"))
        sp_ = sum(1 for x in g if (((x.get("markets") or {}).get("15") or {}).get("event", {}).get("spread") or [{}])[0]
                  .get("bet_info", {}).get("tickets", {}).get("percent") is not None)
        # Dec 9 2026: 0 NBA games on an NBA off day (ESPN also lists 0) was logged as an Action Network failure
        no_slate = ok and not g and sp not in ("nfl", "ncaaf") and espn_games.get(sp) == 0
        add("Action Network", "Action Network odds", "8-book lines incl. Caesars, opener, public splits", sp.upper(),
            "spread, total, moneyline, public splits", ok and (len(g) > 0 or no_slate), lat,
            err or (f"no {sp.upper()} games today (ESPN lists none either)" if no_slate
                    else f"{len(g)} games, Caesars quoted on {cz}, public splits on {sp_}"))
    r, lat, err = probe("https://www.actionnetwork.com/nba/props/points", headers={"User-Agent": "Mozilla/5.0"})
    add("Action Network props page", "Action Network props page", "consensus prop lines (fallback)", "NBA, NCAAB, NFL",
        "props", r is not None and r.status_code == 200, lat, err or f"HTTP {r.status_code}")
    # FanDuel direct
    # UFC: ESPN cards/results and Action Network fight odds
    r, lat, err = probe("https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard")
    ok = r is not None and r.status_code == 200
    ev = r.json().get("events", []) if ok else []
    add("ESPN UFC scoreboard", "ESPN UFC scoreboard", "UFC fight cards, results, rounds", "UFC", "moneyline, rounds",
        ok and len(ev) > 0, lat, err or f"{len(ev)} events, {sum(len(e.get('competitions', [])) for e in ev)} fights")
    r, lat, err = probe(f"https://api.actionnetwork.com/web/v2/scoreboard/ufc?bookIds={','.join(map(str, BOOKS))}&date={d:%Y%m%d}&periods=event")
    ok = r is not None and r.status_code == 200
    add("Action Network", "Action Network ufc odds", "UFC moneylines and rounds totals incl. Caesars", "UFC", "moneyline, rounds",
        ok, lat, err or f"{len(r.json().get('competitions', [])) if ok else 0} fights on {d}")
    for sp in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
        t = time.time()
        g = fanduel.game_lines(sp)
        add("FanDuel Sportsbook direct", fanduel.SRC, "FanDuel's own lines and props", sp.upper(),
            "spread, total, moneyline, props", len(g) > 0, round(time.time() - t, 2),
            f"{len(g)} upcoming games with lines")
    # Other live sources
    r, lat, err = probe(f"https://barttorvik.com/{d.year + (1 if d.month >= 8 else 0)}_super_sked.json")
    ok = r is not None and r.status_code == 200
    add("BartTorvik T-Rank", "BartTorvik", "NCAAB ratings and predicted margins", "NCAAB", "spread, total", ok, lat,
        err or (f"{len(r.json())} games in schedule file" if ok else f"HTTP {r.status_code}, schedule file not served"))
    r, lat, err = probe("https://moneypuck.com/moneypuck/playerData/careers/gameByGame/regular/teams/BOS.csv", timeout=60)
    ok = r is not None and r.status_code == 200
    detail = err
    if ok:
        # Boston does not play every day; use the latest game across all teams the model has saved.
        detail = moneypuck_detail(r.text)
    add("MoneyPuck", "MoneyPuck", "NHL expected goals", "NHL", "spread, total, moneyline", ok, lat,
        detail or (err if not ok else "latest game date unavailable"))
    r, lat, err = probe(f"https://api-web.nhle.com/v1/score/{(d - dt.timedelta(days=1)).isoformat()}")
    ok = r is not None and r.status_code == 200
    add("NHL official API", "NHL official API", "official NHL scores, shootouts", "NHL", "results", ok, lat,
        err or f"{len(r.json().get('games', [])) if ok else 0} games yesterday")
    r, lat, err = probe(f"https://www.dailyfaceoff.com/starting-goalies/{d.isoformat()}")
    ok = r is not None and r.status_code == 200 and "__NEXT_DATA__" in r.text
    add("Daily Faceoff", "Daily Faceoff", "starting goalies", "NHL", "spread, total, moneyline", ok, lat,
        err or ("page has data" if ok else "no data block"))
    t = time.time()
    rows, url = nba_official.report(d)
    info = dict(nba_official.LAST_INFO)
    nba_ok = len(rows) > 0 or bool(url and info.get("valid"))
    nba_detail = f"{len(rows)} players in {url.rsplit('/', 1)[-1] if url else 'no report'}"
    if url and not rows and info.get("valid"):
        nba_detail += (f" (teams not yet submitted: {info.get('not_submitted', 0)})" if info.get("not_submitted")
                       else " (no games on the report)")
    elif url and not rows:
        nba_detail += " (PDF parsed to 0 rows, layout change?)"
    add("NBA official injury report", nba_official.SRC, "official NBA injury statuses", "NBA", "injuries", nba_ok,
        round(time.time() - t, 2), nba_detail)
    t = time.time()
    log = nba_stats.team_game_log("2026-27", current=True)
    add("stats.nba.com", nba_stats.SRC, "NBA pace and efficiency", "NBA", "spread", not log.empty, round(time.time() - t, 2),
        f"{len(log) // 2} games, latest {log.date.max() if not log.empty else '-'}")
    t = time.time()
    sao = source_merge.sao_splits("nba")
    add("ScoresAndOdds", "ScoresAndOdds", "public bets % and money % (cross-check)", "NBA, NFL (NHL/NCAAB when posted)",
        "public splits", True, round(time.time() - t, 2), f"{len(sao)} NBA split cards")
    for name, url in (("Open-Meteo weather", "https://api.open-meteo.com/v1/forecast?latitude=39.9&longitude=-75.2&hourly=wind_speed_10m&forecast_days=1"),
                      ("Open-Meteo weather archive", f"https://archive-api.open-meteo.com/v1/archive?latitude=39.9&longitude=-75.2&start_date={d - dt.timedelta(days=10)}&end_date={d - dt.timedelta(days=9)}&hourly=wind_speed_10m"),
                      ("Open-Meteo geocoding", "https://geocoding-api.open-meteo.com/v1/search?name=Green+Bay&count=1"),
                      ("National Weather Service", "https://api.weather.gov/points/39.9,-75.2")):
        r, lat, err = probe(url)
        add(name, name, "kickoff weather and venue location for outdoor football (NFL, NCAAF)", "NFL, NCAAF", "total, spread",
            r is not None and r.status_code == 200, lat, err or f"HTTP {r.status_code}")
    for name, url in (("Caesars Sportsbook direct", "https://api.americanwagering.com/regions/us/locations/nj/brands/czr/sb/v3/sports/basketball/events/schedule"),
                      ("DraftKings Sportsbook direct", "https://sportsbook-nash.draftkings.com/sites/US-SB/api/v5/eventgroups/42648?format=json"),
                      ("VSIN DraftKings splits", "https://data.vsin.com/betting-splits/?view=dk"),
                      ("NBA live CDN (cdn.nba.com)", "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json")):
        r, lat, err = probe(url)
        res.append({"source": name, "label": name, "used_for": "not used (blocked or paid); health status unavailable, not an alert",
                    "sports": "", "bet_types": "", "ok": False, "status": "unavailable",
                    "latency_s": lat, "detail": err or f"HTTP {r.status_code}; not bypassed"})

    doc = source_merge.document(d=d)
    st = health.update_status()
    out = {"date": a.date, "checked_at": dt.datetime.now(PT).strftime("%b %-d, %-I:%M %p PT"), "results": res,
           "odds_check_summary": {s: sum(1 for g in doc["games"] if g["status"] == s)
                                  for s in ("agree", "books split", "source conflict")},
           "failures": FAILURES}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"source_audit_{a.date}.json").write_text(json.dumps(out, indent=1))
    md = [f"# Source audit {a.date} ({out['checked_at']})", "", "| Source | Sports | Bet types | Up | Seconds | Detail |",
          "|---|---|---|---|---|---|"]
    md += [f"| {r['source']} | {r['sports']} | {r['bet_types']} | {'yes' if r['ok'] else 'NO'} | {r['latency_s']} | {r['detail']} |"
           for r in res]
    md += ["", f"Odds cross-check: {out['odds_check_summary']} games"]
    (REPORTS / f"source_audit_{a.date}.md").write_text("\n".join(md))
    if not a.no_write:
        repo = Path(a.repo)
        _atomic_write(repo / "odds_check.json", json.dumps(doc, indent=1, ensure_ascii=False))
        try:  # odds_check was just refreshed: fill blank market lines in games.json / football_week.json from it
            from betting_model.market_join import fill_repo
            print("market join:", json.dumps(fill_repo(repo)))
        except Exception as e:
            print(f"market join skipped: {e!r}")
        hp = repo / "health.json"
        h = json.loads(hp.read_text()) if hp.exists() else {}
        h["sources"] = health.build({}, {}, [])["sources"]
        h["updated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _atomic_write(hp, json.dumps(h, indent=1, ensure_ascii=False))
    print("\n".join(md))


if __name__ == "__main__":
    main()
