"""Primary injury feeds wired end-to-end (Dec 22 2026): NBA official report over ESPN, Covers NCAAB report."""
import datetime as dt
import json

import pandas as pd
import pytest

from betting_model import covers_injuries as C
from betting_model import injuries as I
from betting_model import nba_official as N

NBA_TEXT = """                                         Injury Report: 12/22/26 04:15 AM

Game Date    Game Time    Matchup   Team                       Player Name             Current Status   Reason

12/22/2026   07:00 (ET)   TOR@WAS   Toronto Raptors            Barnes, Scottie         Out              Injury/Illness - Right Knee Strain

                                                               Poeltl, Jakob           Questionable     Injury/Illness - Right Oblique Strain

                                    Washington Wizards         Champagnie, Justin      Out              Injury/Illness - Right Foot Surgery

             10:30 (ET)   DAL@GSW   Dallas Mavericks           de Larrea, Sergio       Probable         Injury/Illness - Right Knee Sprain

                                                               Martin, Caleb           Available        Injury/Illness - Right Thumb Splint

                                                               Curry, Stephen          Questionable

12/23/2026   07:00 (ET)   TOR@MEM   Toronto Raptors                                                 NOT YET SUBMITTED

                                    Memphis Grizzlies                                               NOT YET SUBMITTED
"""

COVERS_HTML = """
<a id="Duke"></a>
<section><table><tbody><tr>
<td class="covers-CoversSeasonInjuries-teamNameColumn"><div><a class="x" href="/sport/basketball/ncaab/teams/main/duke-blue-devils">Duke<br><span>Blue Devils</span></a></div></td>
<td class="covers-CoversSeasonInjuries-injuryCountColumn">(2)</td></tr></tbody></table>
<div id="injuryCollapseDUKE"><table><tbody>
<tr><td><a href='/sport/basketball/ncaab/players/1/maxime-meyer' class='player-link' data-linkcont='' rel='nofollow'>M. Meyer</a></td>
<td>C</td><td><b>Out - Hip</b><br>(Wed, Dec 16)</td><td></td></tr>
<tr><td><a href='/sport/basketball/ncaab/players/2/patrick-ngongba-ii' class='player-link' data-linkcont='' rel='nofollow'>P. Ngongba II</a></td>
<td>C</td><td><b>Questionable - Ankle</b><br>(Mon, Dec 14)</td><td></td></tr>
</tbody></table></div></section>
<a id="NC State"></a>
<section><table><tbody><tr>
<td><a href="/sport/basketball/ncaab/teams/main/north-carolina-state-wolfpack">NC State</a></td>
<td class="covers-CoversSeasonInjuries-injuryCountColumn">(1)</td></tr></tbody></table>
<div><table><tbody>
<tr><td><a href='/sport/basketball/ncaab/players/3/kyle-evans' class='player-link'>K. Evans</a></td>
<td>F</td><td><b>Questionable - Undisclosed</b><br>(Thu, Dec 10)</td><td></td></tr>
</tbody></table></div></section>
"""


def _espn(team, player, status, fantasy="", pid=""):
    return {"team": team, "player": player, "pid": pid, "status": status, "fantasy": fantasy, "date": "",
            "detail": "", "play_prob": I.status_prob(status, fantasy)}


# ------------------------------------------------------------------ NBA official PDF parsing
def test_nba_parse_rows_dates_and_lowercase_surname():
    rows = N.parse_text(NBA_TEXT)
    names = {r["player"]: r for r in rows}
    assert names["Scottie Barnes"]["status"] == "Out" and names["Scottie Barnes"]["game_date"] == "12/22/2026"
    assert names["Sergio de Larrea"]["status"] == "Probable"
    assert names["Caleb Martin"]["status"] == "Available"
    assert names["Stephen Curry"]["team"] == "Dallas Mavericks"


def test_nba_team_submissions_and_timestamp():
    subs = N.team_submissions(NBA_TEXT)
    assert subs[("12/22/2026", "Toronto Raptors")] == "submitted"
    assert subs[("12/22/2026", "Washington Wizards")] == "submitted"
    assert subs[("12/23/2026", "Toronto Raptors")] == "not_submitted"
    assert subs[("12/23/2026", "Memphis Grizzlies")] == "not_submitted"
    assert N.report_timestamp(NBA_TEXT) == "12/22/26 04:15 AM"


# ------------------------------------------------------------------ merge / priority / dedupe
def test_merge_official_wins_adds_and_dedupes():
    official = N.parse_text(NBA_TEXT)
    subs = N.team_submissions(NBA_TEXT)
    espn = [_espn("Toronto Raptors", "Scottie Barnes", "Out", "OUT", "1"),
            _espn("Toronto Raptors", "Jakob Poeltl", "Day-To-Day", "GTD", "2"),
            _espn("Dallas Mavericks", "Sergio de Larrea", "Out", "GTD", "3"),
            _espn("Dallas Mavericks", "Caleb Martin", "Day-To-Day", "GTD", "4"),
            _espn("Memphis Grizzlies", "Ja Morant", "Out", "OUT", "5"),
            _espn("Toronto Raptors", "Old ESPN Guy", "Out", "OUT", "6")]
    rows, info = I.merge_nba_official(espn, official, subs)
    by = {(r["team"], r["player"]): r for r in rows}
    assert len(by) == len(rows)                                   # no duplicates
    assert by[("Toronto Raptors", "Jakob Poeltl")]["status"] == "Questionable"
    assert by[("Toronto Raptors", "Jakob Poeltl")]["fantasy"] == ""   # ESPN GTD tag does not override official
    assert by[("Dallas Mavericks", "Sergio de Larrea")]["status"] == "Probable"
    assert by[("Dallas Mavericks", "Caleb Martin")]["status"] == "Available"
    assert by[("Dallas Mavericks", "Caleb Martin")]["play_prob"] == 1.0
    assert by[("Dallas Mavericks", "Stephen Curry")]["source"] == "NBA official"   # official-only player added
    # not on the submitted official report: dropped for 12/22, kept only for 12/23 (Toronto not yet submitted)
    assert by[("Toronto Raptors", "Old ESPN Guy")]["game_dates"] == ["2026-12-23"]
    assert not I.report_applies(by[("Toronto Raptors", "Old ESPN Guy")], "2026-12-22")
    assert by[("Memphis Grizzlies", "Ja Morant")]["source"] == "ESPN"             # team not yet submitted: ESPN
    assert info["added_from_official"] >= 1 and info["espn_dropped"] == 1


def test_merge_without_official_is_espn_only():
    espn = [_espn("Toronto Raptors", "Scottie Barnes", "Out", "OUT", "1")]
    rows, info = I.merge_nba_official(espn, [], {})
    assert [r["source"] for r in rows] == ["ESPN"] and info["submitted_team_dates"] == 0


def test_nba_reports_falls_back_to_espn_on_error(monkeypatch):
    espn = [_espn("Toronto Raptors", "Scottie Barnes", "Out", "OUT", "1")]
    monkeypatch.setattr(I, "espn_reports", lambda sport: list(espn))

    def boom(*a, **k):
        raise OSError("HTTP 503")
    monkeypatch.setattr(N, "report", boom)
    rows = I.nba_reports()
    assert len(rows) == 1 and rows[0]["source"] == "ESPN"
    assert I.LAST_SOURCES["nba"]["fallback_espn"] is True


def test_nba_reports_falls_back_when_no_pdf_yet(monkeypatch):
    monkeypatch.setattr(I, "espn_reports", lambda sport: [_espn("Boston Celtics", "X Y", "Out", "OUT", "9")])
    monkeypatch.setattr(N, "report", lambda *a, **k: ([], ""))
    rows = I.nba_reports()
    assert rows and all(r["source"] == "ESPN" for r in rows)


def test_official_rows_apply_to_their_game_dates_only():
    assert I.report_applies({"game_dates": ["2026-12-22"]}, "2026-12-22")
    assert not I.report_applies({"game_dates": ["2026-12-22"]}, "2026-12-23")
    assert I.report_applies({"game_dates": []}, "2026-12-23")


# ------------------------------------------------------------------ Covers NCAAB
def test_covers_parse_html():
    rows = C.parse_html(COVERS_HTML, dt.date(2026, 12, 22))
    assert len(rows) == 3
    m = {r["player"]: r for r in rows}
    assert m["Maxime Meyer"]["team_slug"] == "duke-blue-devils" and m["Maxime Meyer"]["status"] == "Out"
    assert m["Maxime Meyer"]["detail"] == "Hip" and m["Maxime Meyer"]["note_date"] == "2026-12-16"
    assert m["Patrick Ngongba II"]["status"] == "Questionable"
    assert m["Kyle Evans"]["team_slug"] == "north-carolina-state-wolfpack"


def test_covers_note_date_year_rollover():
    assert C.parse_note_date("Tue, Dec 15", dt.date(2027, 1, 5)) == "2026-12-15"
    assert C.parse_note_date("Mon, Nov 2", dt.date(2026, 12, 22)) == "2026-11-02"
    assert C.parse_note_date("", dt.date(2026, 12, 22)) == ""


def test_covers_fetch_failure_returns_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "CACHE_FILE", tmp_path / "none.html.gz")

    def boom(*a, **k):
        raise OSError("timeout")
    monkeypatch.setattr(C.requests, "get", boom)
    assert C.ncaab_reports() == []


def test_covers_http_403_returns_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "CACHE_FILE", tmp_path / "none.html.gz")

    class R:
        status_code = 403
        text = "forbidden"
    monkeypatch.setattr(C.requests, "get", lambda *a, **k: R())
    assert C.ncaab_reports() == []


def _pg():
    return pd.DataFrame([
        {"game_id": "g1", "team_id": "150", "player_id": "p1", "name": "Maxime Meyer", "dnp": 0, "minutes": 20.0},
        {"game_id": "g2", "team_id": "150", "player_id": "p2", "name": "Patrick Ngongba II", "dnp": 0, "minutes": 25.0},
        {"game_id": "g1", "team_id": "152", "player_id": "p3", "name": "Kyle Evans", "dnp": 1, "minutes": 0.0},
    ])


def test_ncaab_reports_map_teams_players_and_drop_stale(monkeypatch):
    monkeypatch.setattr(C, "ncaab_reports", lambda today=None: C.parse_html(COVERS_HTML, dt.date(2026, 12, 22)))
    games = pd.DataFrame([{"game_id": "g1", "date": "2026-12-10", "home_id": "150", "home_name": "Duke Blue Devils",
                           "away_id": "152", "away_name": "NC State Wolfpack"},
                          {"game_id": "g2", "date": "2026-12-18", "home_id": "150", "home_name": "Duke Blue Devils",
                           "away_id": "99", "away_name": "Other Team"}])
    rows = I.ncaab_reports(_pg(), games)
    by = {r["player"]: r for r in rows}
    # Ngongba played on Dec 18, after his Dec 14 note -> stale, dropped
    assert "Patrick Ngongba II" not in by
    assert by["Maxime Meyer"]["pid"] == "p1" and by["Maxime Meyer"]["team"] == "Duke Blue Devils"
    assert by["Maxime Meyer"]["status"] == "Out" and by["Maxime Meyer"]["play_prob"] == 0.0
    # alias: ESPN 'NC State Wolfpack' -> Covers 'north-carolina-state-wolfpack'
    assert by["Kyle Evans"]["team_id"] == "152" and by["Kyle Evans"]["source"] == "Covers"
    assert I.LAST_SOURCES["ncaab"]["stale_dropped"] == 1


def test_ncaab_reports_empty_when_covers_unavailable(monkeypatch):
    monkeypatch.setattr(C, "ncaab_reports", lambda today=None: [])
    assert I.ncaab_reports(_pg(), None) == []
    assert I.LAST_SOURCES["ncaab"]["fallback_estimates"] is True


def test_live_reports_dispatch(monkeypatch):
    monkeypatch.setattr(I, "espn_reports", lambda sport: [{"sport": sport}])
    monkeypatch.setattr(I, "nba_reports", lambda: [{"nba": True}])
    monkeypatch.setattr(I, "ncaab_reports", lambda pg=None, games=None: [{"ncaab": True}])
    assert I.live_reports("nba") == [{"nba": True}]
    assert I.live_reports("ncaab") == [{"ncaab": True}]
    assert I.live_reports("nhl") == [{"sport": "nhl"}]


# ------------------------------------------------------------------ injuries.json notes -> gates
def test_gate_reads_tagged_statuses():
    from betting_model import pick_gates as G
    row = {"notes": [{"team": "Duke Blue Devils", "player": "A B", "status": "Questionable (Covers, Ankle)",
                      "play_prob": "50%", "impact": "-1.2 pts"}]}
    g = G.gate_injury("ncaab", row, 1.0, "")
    assert g["status"] == "fail"            # open question still caught with the source tag
    row2 = {"notes": [{"team": "Duke Blue Devils", "player": "A B", "status": "Out (Covers, Hip)",
                       "play_prob": "0%", "impact": "-0.2 pts"}]}
    assert G.gate_injury("ncaab", row2, 1.0, "")["status"] == "pass"
    row3 = {"notes": [{"team": "Dallas Mavericks", "player": "S D", "status": "Questionable (NBA official)",
                       "play_prob": "50%", "impact": "-1.0 pts"}]}
    assert G.gate_injury("nba", row3, 1.0, "")["status"] == "fail"


def test_injuries_json_schema_keeps_tagged_notes():
    from betting_model.results_feed import build_injuries
    doc = build_injuries([{"sport": "NBA", "game": "A at B", "notes": [
        {"team": "B", "player": "P Q", "status": "Questionable (NBA official)", "play_prob": "50%", "impact": "-1.0 pts"}]}])
    n = doc["games"][0]["notes"][0]
    assert set(n) == {"team", "player", "status", "play_prob", "impact"}
    assert n["status"] == "Questionable (NBA official)"


# ------------------------------------------------------------------ health.json
def test_health_lists_covers_source():
    from betting_model import health
    row = health._covers_ncaab_row()
    assert row is None or (row["name"] == "Covers NCAAB injury report" and row["status"] == "ok")
    assert "NBA official injury report" in health.SOURCES
