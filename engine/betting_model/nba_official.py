"""NBA's official injury report (the league's own PDF, published several times a day on official.nba.com).

Public, no login: the index page https://official.nba.com/nba-injury-report-<season>-season/ links PDFs at
ak-static.cms.nba.com/referee/injury/Injury-Report_<YYYY-MM-DD>_<HH_MM><AM|PM>.pdf (times are US Eastern).
Statuses: Out, Doubtful, Questionable, Probable, Available. This is the authoritative NBA source (teams are fined
for wrong reports); ESPN's report is a re-publication that can lag. Requires poppler's `pdftotext` on the box.
"""
from __future__ import annotations

import datetime as dt
import gzip
import re
import subprocess
import tempfile

import requests

from .config import CACHE
from .fetch import FAILURES, SUCCESSES

UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)"}
SRC = "NBA official injury report"
TEAMS = ["Atlanta Hawks", "Boston Celtics", "Brooklyn Nets", "Charlotte Hornets", "Chicago Bulls", "Cleveland Cavaliers",
         "Dallas Mavericks", "Denver Nuggets", "Detroit Pistons", "Golden State Warriors", "Houston Rockets",
         "Indiana Pacers", "LA Clippers", "Los Angeles Lakers", "Memphis Grizzlies", "Miami Heat", "Milwaukee Bucks",
         "Minnesota Timberwolves", "New Orleans Pelicans", "New York Knicks", "Oklahoma City Thunder", "Orlando Magic",
         "Philadelphia 76ers", "Phoenix Suns", "Portland Trail Blazers", "Sacramento Kings", "San Antonio Spurs",
         "Toronto Raptors", "Utah Jazz", "Washington Wizards"]
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
# same scale as injuries.STATUS_PLAY_PROB uses for ESPN wording
PLAY_PROB = {"Out": 0.0, "Doubtful": 0.15, "Questionable": 0.5, "Probable": 0.9, "Available": 1.0}
_W = r"[A-Za-z'.\-]+(?: [A-Za-z'.\-]+)*"
# surnames can start lower-case ("de Larrea, Sergio", "van Vleet, Fred"): allow lower-case letters at the start
ROW = re.compile(r"(?P<name>[A-Za-z'.\-]+(?: [A-Za-z'.\-]+)*, " + _W + r")\s{2,}(?P<status>" + "|".join(STATUSES) + r")\b")
GAME_DATE = re.compile(r"^\s*(\d{2}/\d{2}/\d{4})\b")
REPORT_TS = re.compile(r"Injury Report:\s*(\d{2}/\d{2}/\d{2})\s+(\d{1,2}:\d{2}\s*[AP]M)")
MATCHUP = re.compile(r"\b([A-Z]{2,4})@([A-Z]{2,4})\b")
# Dec 9 2026: on a day with no NBA games the morning reports list only tomorrow's teams as "NOT YET SUBMITTED"
# (no player rows). That is a valid report, not a parse failure; LAST_INFO says why a report had 0 rows.
LAST_INFO: dict = {}
LAST_TEXT: dict = {"text": ""}   # pdftotext output of the report returned by report()


def report_info(text: str, rows: list[dict]) -> dict:
    """{"rows", "matchups", "not_submitted", "valid"}: valid = a real report page (has the Injury Report header and
    either player rows or matchups whose teams have not submitted yet)."""
    ns = len(re.findall(r"NOT YET SUBMITTED", text))
    mus = len(set(MATCHUP.findall(text)))
    valid = "Injury Report:" in text and (bool(rows) or ns > 0 or mus == 0)
    return {"rows": len(rows), "matchups": mus, "not_submitted": ns, "valid": valid}


def season_label(d: dt.date) -> str:
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{str(y + 1)[2:]}"


def latest_pdf_url(d: dt.date) -> str | None:
    url = f"https://official.nba.com/nba-injury-report-{season_label(d)}-season/"
    try:
        r = requests.get(url, headers=UA, timeout=20)
    except Exception as e:
        FAILURES.append({"source": SRC, "url": url, "error": repr(e)[:80]})
        return None
    links = re.findall(r"https://ak-static\.cms\.nba\.com/referee/injury/Injury-Report_[\w\-]+\.pdf", r.text)
    day = [l for l in links if f"_{d:%Y-%m-%d}_" in l]
    if r.status_code != 200 or not links:
        FAILURES.append({"source": SRC, "url": url, "error": f"HTTP {r.status_code}, {len(links)} links"})
        return None

    def key(l):
        m = re.search(r"_(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})(AM|PM)\.pdf", l)
        h = int(m.group(2)) % 12 + (12 if m.group(4) == "PM" else 0)
        return (m.group(1), h, int(m.group(3)))
    pool = day or links
    return max(pool, key=key)


def parse_text(text: str) -> list[dict]:
    """pdftotext -layout output -> [{team, player, status, matchup, reason, play_prob, game_date}]."""
    out, team, matchup, gdate = [], "", "", ""
    for line in text.splitlines():
        gd = GAME_DATE.search(line)
        if gd:
            gdate = gd.group(1)
        m = MATCHUP.search(line)
        if m:
            matchup = m.group(0)
        for t in TEAMS:
            if t in line:
                team = t
                break
        r = ROW.search(line)
        if not r or not team:
            continue
        last, first = [x.strip() for x in r.group("name").split(",", 1)]
        reason = line[r.end():].strip()
        out.append({"team": team, "player": f"{first} {last}", "status": r.group("status"), "matchup": matchup,
                    "reason": reason, "play_prob": PLAY_PROB[r.group("status")], "game_date": gdate})
    return out


def team_submissions(text: str) -> dict:
    """{(game_date 'MM/DD/YYYY', team): 'submitted' | 'not_submitted'} for every team listed on the report.
    A team listed as NOT YET SUBMITTED has no official statuses yet (ESPN stays the source for it)."""
    out, gdate = {}, ""
    for line in text.splitlines():
        gd = GAME_DATE.search(line)
        if gd:
            gdate = gd.group(1)
        for t in TEAMS:
            if t in line:
                out[(gdate, t)] = "not_submitted" if "NOT YET SUBMITTED" in line else "submitted"
                break
    return out


def report_timestamp(text: str) -> str:
    """'Injury Report: 12/22/26 04:15 AM' -> '12/22/26 04:15 AM' (US Eastern), '' if missing."""
    m = REPORT_TS.search(text)
    return f"{m.group(1)} {m.group(2)}" if m else ""


def report(d: dt.date | None = None) -> tuple[list[dict], str]:
    """Latest official report for date d (Pacific). Returns (rows, pdf url or '')."""
    d = d or dt.datetime.now(dt.timezone(dt.timedelta(hours=-8))).date()
    LAST_INFO.clear()
    url = latest_pdf_url(d)
    if not url:
        return [], ""
    cache = CACHE / "nba_official_inj" / (url.rsplit("/", 1)[1] + ".txt.gz")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        with gzip.open(cache, "rt") as f:
            text = f.read()
        rows = parse_text(text)
        LAST_INFO.clear()
        LAST_INFO.update(report_info(text, rows), url=url)
        LAST_TEXT["text"] = text
        if rows or LAST_INFO.get("valid"):
            SUCCESSES[SRC] = SUCCESSES.get(SRC, 0) + 1
        return rows, url
    try:
        r = requests.get(url, headers=UA, timeout=30)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            FAILURES.append({"source": SRC, "url": url, "error": f"HTTP {r.status_code}"})
            return [], url
        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(r.content)
            tmp.flush()
            text = subprocess.run(["pdftotext", "-layout", tmp.name, "-"], capture_output=True, text=True,
                                  timeout=60).stdout
    except Exception as e:
        FAILURES.append({"source": SRC, "url": url, "error": repr(e)[:80]})
        return [], url
    with gzip.open(cache, "wt") as f:
        f.write(text)
    LAST_TEXT["text"] = text
    rows = parse_text(text)
    info = report_info(text, rows)
    LAST_INFO.clear()
    LAST_INFO.update(info, url=url)
    if rows or info["valid"]:   # 0 rows with every team "NOT YET SUBMITTED" (or no games) is a valid report
        SUCCESSES[SRC] = SUCCESSES.get(SRC, 0) + 1
    else:
        FAILURES.append({"source": SRC, "url": url, "error": "PDF parsed to 0 rows (layout change?)"})
    return rows, url


def compare_with_espn(official: list[dict], espn: list[dict]) -> dict:
    """Agreement between the official report and ESPN for players on both, plus players only on one."""
    from .injuries import _norm_name
    e = {_norm_name(r["player"]): r for r in espn}
    both = agree = 0
    diffs, only_off = [], []
    for r in official:
        if r["status"] == "Available" or r["reason"].startswith("G League"):
            continue
        x = e.get(_norm_name(r["player"]))
        if not x:
            only_off.append(f"{r['player']} ({r['team']}) {r['status']}")
            continue
        both += 1
        if abs(float(x.get("play_prob", 0.5)) - r["play_prob"]) < 0.2:
            agree += 1
        else:
            diffs.append(f"{r['player']}: official {r['status']}, ESPN {x.get('status')}")
    return {"on_both": both, "agree": agree, "differ": diffs, "only_official": only_off}
