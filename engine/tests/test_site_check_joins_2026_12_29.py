import datetime as dt
import json

from betting_model import market_join as mj
from betting_model import source_merge as sm


def _src(away, home, start, spread=None, abbr=("", "")):
    books = {}
    if spread is not None:
        books = {68: {"spread_home": spread, "spread_odds_home": -110, "total": 150.5, "over_odds": -110}}
    return {"away": away, "home": home, "away_abbr": abbr[0], "home_abbr": abbr[1], "start_utc": start,
            "books": books, "an_split": {}, "spread_home": None, "total": None}


def test_miami_aliases_and_cross_day_schedule(monkeypatch):
    d1, d2 = dt.date(2026, 12, 29), dt.date(2026, 12, 30)
    t1, t2 = "2026-12-30T01:00:00Z", "2026-12-30T23:00:00Z"
    espn = {
        d1: [_src("NC State Wolfpack", "Miami Hurricanes", t1, abbr=("NCSU", "MIA"))],
        d2: [_src("Akron Zips", "Massachusetts Minutemen", t2)],
    }
    an = {
        d1: [_src("North Carolina State Wolfpack", "Miami (FL) Hurricanes", t1, -8.5, ("NCST", "MIA")),
             _src("Akron Zips", "Massachusetts Minutemen", "2026-12-30T00:00:00Z", -4.0)],
        d2: [],
    }
    monkeypatch.setattr(sm, "espn_slate", lambda s, d: espn.get(d, []))
    monkeypatch.setattr(sm, "_an_day", lambda s, d, today: an.get(d, []))
    monkeypatch.setattr(sm.fanduel, "game_lines", lambda s: [])
    monkeypatch.setattr(sm, "sao_splits", lambda s: [])
    out = sm.document(sports=("ncaab",), d=d1)["games"]
    assert len(out) == 2
    by = {g["game"]: g for g in out}
    assert by["NC State Wolfpack at Miami Hurricanes"]["consensus_spread"] == "Miami Hurricanes -8.5"
    a = by["Akron Zips at Massachusetts Minutemen"]
    assert a["tip_time"] == "2026-12-30T15:00-08:00"
    assert a["consensus_spread"] == "Massachusetts Minutemen -4"
    assert mj.TEAM_ALIASES.get("Miami (OH) RedHawks", "Miami (OH) RedHawks") == "Miami (OH) RedHawks"


def test_espn_doubleheader_keeps_both_games():
    d = dt.date(2026, 12, 29)
    espn = [_src("Away Team", "Home Team", "2026-12-29T20:00:00Z"),
            _src("Away Team", "Home Team", "2026-12-30T20:00:00Z")]
    rows = [{"sport": "NCAAB", "game": "Away Team at Home Team", "tip_time": "2026-12-29T12:00-08:00"},
            {"sport": "NCAAB", "game": "Away Team at Home Team", "tip_time": "2026-12-30T12:00-08:00"}]
    assert sm.reconcile_espn_schedule(rows, "ncaab", espn, d) == rows


def test_newer_consensus_updates_only_upcoming_display_lines(tmp_path):
    now = dt.datetime(2026, 12, 29, 16, 0, tzinfo=dt.timezone.utc)

    def g(name, tip, spread):
        return {"sport": "NCAAB", "game": name, "tip_time": tip, "market_spread": spread, "market_total": "140.5",
                "locksai_margin": name.split(" at ")[1] + " -5.0", "agreement": "lean"}

    future, past = "2026-12-29T17:00-08:00", "2026-12-29T07:00-08:00"
    games = {"updated_at": "2026-12-29T15:00:00Z", "games": [
        g("Away Team at Home Team", future, "-4.5"),
        g("Old Away at Old Home", past, "-4.5"),
        g("No Line Away at No Line Home", future, "-4.5")]}
    odds = {"updated_at": "2026-12-29T15:10:00Z", "games": [
        {"sport": "NCAAB", "game": "Away Team at Home Team", "tip_time": future, "books_quoted": "8",
         "consensus_spread": "Home Team -5", "consensus_total": "141"},
        {"sport": "NCAAB", "game": "Old Away at Old Home", "tip_time": past, "books_quoted": "8",
         "consensus_spread": "Old Home -5", "consensus_total": "141"},
        {"sport": "NCAAB", "game": "No Line Away at No Line Home", "tip_time": future, "books_quoted": "0",
         "consensus_spread": "", "consensus_total": ""}]}
    (tmp_path / "games.json").write_text(json.dumps(games))
    (tmp_path / "odds_check.json").write_text(json.dumps(odds))
    (tmp_path / "picks.json").write_text('{"picks": []}')
    assert mj.sync_current_markets(tmp_path, now)["games.json"] == 1
    out = json.loads((tmp_path / "games.json").read_text())["games"]
    assert (out[0]["market_spread"], out[0]["market_total"]) == ("-5.0", "141.0")
    assert out[1]["market_spread"] == "-4.5" and out[2]["market_spread"] == "-4.5"
    assert (tmp_path / "picks.json").read_text() == '{"picks": []}'
    games["updated_at"] = "2026-12-29T15:20:00Z"
    (tmp_path / "games.json").write_text(json.dumps(games))
    assert mj.sync_current_markets(tmp_path, now)["games.json"] == 0
