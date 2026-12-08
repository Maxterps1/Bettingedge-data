"""Moneyline sanity guard: a book whose moneyline sides are swapped upstream (BetMGM NHL, Dec 8) is blanked, spread and
total are left alone, and the swapped prices never reach odds_check, consensus, snapshots or move/bet alerts."""
import copy
import datetime as dt
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from betting_model import actionnetwork as an  # noqa: E402
from betting_model import linehistory, markets, source_merge as sm  # noqa: E402


@pytest.fixture(autouse=True)
def _no_logfile(monkeypatch):
    monkeypatch.setattr(an, "ML_GUARD_LOGFILE", None)
    an.REVERSED_ML_LOG.clear()
    an._SEEN_GUARD.clear()


def _book(sp, mlh, mla, total=6.0):
    return {"spread_home": sp, "spread_odds_home": 150, "spread_odds_away": -180, "ml_home": mlh, "ml_away": mla,
            "total": total, "over_odds": -110, "under_odds": -110}


def _game():
    return {68: _book(-1.5, -380, 300), 69: _book(-1.5, -390, 310), 71: _book(-1.5, -385, 300),
            75: _book(-1.5, 300, -375), 79: _book(-1.5, -380, 305)}


def test_reversed_book_blanked_spread_total_kept():
    b = _game()
    n = an.drop_reversed_moneylines(b, "nhl", "Rangers at Hurricanes")
    assert n == 1
    assert b[75]["ml_home"] is None and b[75]["ml_away"] is None
    assert b[75]["spread_home"] == -1.5 and b[75]["total"] == 6.0 and b[75]["spread_odds_home"] == 150
    assert b[68]["ml_home"] == -380                      # others untouched
    assert an.REVERSED_ML_LOG and an.REVERSED_ML_LOG[0]["book"] == "BetMGM"


def test_clean_game_untouched():
    b = _game()
    b[75] = _book(-1.5, -370, 295)
    before = copy.deepcopy(b)
    assert an.drop_reversed_moneylines(b, "nhl") == 0 and b == before


def test_needs_two_other_books():
    b = {75: _book(-1.5, 300, -375), 68: _book(-1.5, -380, 300)}
    assert an.drop_reversed_moneylines(b, "nhl") == 0 and b[75]["ml_home"] == 300


def test_small_gap_pickem_not_flagged():
    b = {68: _book(-1.0, -105, -115), 69: _book(-1.0, -105, -115), 71: _book(-1.0, -104, -116),
         75: _book(1.0, -115, -105)}          # near pick'em: gap <= 0.05
    assert an.drop_reversed_moneylines(b, "nba") == 0


def test_book_spread_backing_its_moneyline_is_left_alone():
    # moneyline disagrees with the others, but the book's own spread agrees with its moneyline: not a plain swap
    b = _game()
    b[75] = _book(1.5, 300, -375)               # own spread: away favored; own ML: away favored
    assert an.drop_reversed_moneylines(b, "nhl") == 0 and b[75]["ml_home"] == 300


def test_no_spread_uses_consensus_only():
    b = _game()
    b[75] = {"ml_home": 300, "ml_away": -375}
    assert an.drop_reversed_moneylines(b, "nhl") == 1 and b[75]["ml_home"] is None


def test_blank_or_nan_books_ignored():
    b = _game()
    b[79] = {"ml_home": float("nan"), "ml_away": None, "spread_home": float("nan")}
    assert an.drop_reversed_moneylines(b, "nhl") == 1


def test_model_history_path_is_untouched():
    # drop_partial_game_lines / fetch_lines re-read past seasons for the model: the ML guard must not blank those
    b = _game()
    an.drop_partial_game_lines(b, "nhl")
    assert b[75]["ml_home"] == 300


def _raw(books):
    """Minimal Action Network scoreboard payload for one game with the given {book: (spread, mlh, mla)}."""
    def ev(sp, mlh, mla):
        return {"spread": [{"team_id": 1, "value": sp, "odds": 150}, {"team_id": 2, "value": -sp, "odds": -180}],
                "moneyline": [{"team_id": 1, "odds": mlh}, {"team_id": 2, "odds": mla}],
                "total": [{"side": "over", "value": 6, "odds": -110}, {"side": "under", "value": 6, "odds": -110}]}
    return {"games": [{"id": 9, "status": "scheduled", "start_time": "2026-12-09T00:00:00.000Z", "home_team_id": 1,
                       "away_team_id": 2, "teams": [{"id": 1, "full_name": "Carolina Hurricanes", "abbr": "CAR"},
                                                    {"id": 2, "full_name": "New York Rangers", "abbr": "NYR"}],
                       "markets": {str(b): {"event": ev(*v)} for b, v in books.items()}}]}


RAW = _raw({15: (-1.5, -380, 300), 68: (-1.5, -380, 300), 69: (-1.5, -390, 310), 71: (-1.5, -385, 300),
            75: (-1.5, 300, -375), 79: (-1.5, -380, 305)})


def test_source_merge_row_has_blank_betmgm_ml(monkeypatch):
    monkeypatch.setattr(an, "_fetch_day", lambda sport, d, today: RAW)
    qs = sm._an_day("nhl", dt.date(2026, 12, 8), dt.date(2026, 12, 8))
    bk = qs[0]["books"]
    assert bk[75]["ml_home"] is None and bk[75]["spread_home"] == -1.5
    assert bk[68]["ml_home"] == -380


def test_snapshot_consensus_ignores_swapped_book():
    snap = markets.game_snapshot(copy.deepcopy(RAW["games"][0]) | {"sport": "nhl"})
    assert snap["books"][75].get("ml_home") is None
    assert snap["p_home"] > 0.7 and snap["ml_home"] < -300      # consensus stays on the Carolina favorite


def test_previous_books_blanks_old_swapped_rows(monkeypatch):
    import pandas as pd
    rows = [{"book": b, "spread_home": v["spread_home"], "ml_home": v["ml_home"], "ml_away": v["ml_away"]}
            for b, v in _game().items()]

    class _Con:
        def execute(self, *a, **k):
            class R:
                def fetchone(self):
                    return ("2026-12-08T20:02:00Z",)
            return R()

        def close(self):
            pass

    monkeypatch.setattr(linehistory, "connect", lambda: _Con())
    monkeypatch.setattr(pd, "read_sql", lambda *a, **k: pd.DataFrame(rows))
    prev = linehistory.previous_books("nhl", 9, "2026-12-08T21:00:00Z")
    assert pd.isna(prev[75]["ml_home"]) or prev[75]["ml_home"] is None
    assert prev[68]["ml_home"] == -380


def test_open_and_consensus_books_never_judged_or_voting():
    b = _game()
    b[30] = _book(-1.5, 300, -375)        # 'Open' feed: an older line, may legitimately differ
    b[15] = _book(-1.5, 300, -375)        # 'Consensus' repeats the books
    assert an.drop_reversed_moneylines(b, "nhl") == 1
    assert b[30]["ml_home"] == 300 and b[15]["ml_home"] == 300 and b[75]["ml_home"] is None


def test_log_file_written_once_per_event(tmp_path, monkeypatch):
    f = tmp_path / "ml_guard_log.jsonl"
    monkeypatch.setattr(an, "ML_GUARD_LOGFILE", f)
    for _ in range(3):
        an.drop_reversed_moneylines(_game(), "nhl", "Rangers at Hurricanes")
    assert len(f.read_text().splitlines()) == 1
    an._SEEN_GUARD.clear()                      # a new process reads the file and still does not repeat it
    an.drop_reversed_moneylines(_game(), "nhl", "Rangers at Hurricanes")
    assert len(f.read_text().splitlines()) == 1


def _old_match(espn, an_df):
    import difflib
    import pandas as pd
    ag = an_df.drop_duplicates("an_id")[["an_id", "an_start", "an_home", "an_away"]].copy()
    ag["t"] = pd.to_datetime(ag.an_start, utc=True)
    ag["nh"], ag["na"] = ag.an_home.map(an._n), ag.an_away.map(an._n)
    ag = ag.sort_values("t")
    out = []
    et = pd.to_datetime(espn.start_utc, utc=True)
    for (gid, hn, an_, t) in zip(espn.game_id, espn.home_name.map(an._n), espn.away_name.map(an._n), et):
        c = ag[(ag.t >= t - pd.Timedelta(hours=4)) & (ag.t <= t + pd.Timedelta(hours=4))]
        best, bs, sw = None, 0.0, False
        for _, r in c.iterrows():
            s1 = difflib.SequenceMatcher(None, hn, r.nh).ratio() + difflib.SequenceMatcher(None, an_, r.na).ratio()
            s2 = difflib.SequenceMatcher(None, hn, r.na).ratio() + difflib.SequenceMatcher(None, an_, r.nh).ratio()
            if max(s1, s2) > bs:
                best, bs, sw = r.an_id, max(s1, s2), s2 > s1
        if best is not None and bs >= 1.5:
            out.append({"game_id": gid, "an_id": best, "an_swapped": sw, "match_score": round(bs, 3)})
    m = pd.DataFrame(out)
    if not m.empty:
        m = m.sort_values("match_score", ascending=False).drop_duplicates("an_id")
    return m


def test_match_games_fast_version_equals_original():
    import random
    import pandas as pd
    rnd = random.Random(7)
    teams = ["Boston Bruins", "Boston College Eagles", "Saint Marys Gaels", "St. Mary's Gaels", "Kansas Jayhawks",
             "Kansas State Wildcats", "Utah Utes", "Utah State Aggies", "UConn Huskies", "Connecticut Huskies",
             "Duke Blue Devils", "Duquesne Dukes", "Ohio Bobcats", "Ohio State Buckeyes", "Miami Heat", "Miami Hurricanes"]
    t0 = pd.Timestamp("2026-12-01T00:00:00Z")
    erows, arows = [], []
    for i in range(80):
        h, a = rnd.sample(teams, 2)
        t = t0 + pd.Timedelta(minutes=rnd.choice([0, 30, 90, 240, 241, 600, 1500, 3000]) + 15 * i // 4)
        erows.append({"game_id": 1000 + i, "start_utc": t.isoformat(), "home_name": h, "away_name": a})
        hh, aa = (h, a) if rnd.random() < 0.7 else (a, h)
        arows.append({"an_id": i, "an_start": (t + pd.Timedelta(minutes=rnd.choice([-250, -30, 0, 0, 45, 239, 250]))).isoformat(),
                      "an_home": hh, "an_away": aa})
    espn, ang = pd.DataFrame(erows), pd.DataFrame(arows)
    new, old = an.match_games(espn, ang), _old_match(espn, ang)
    assert len(old) > 10
    assert new.reset_index(drop=True).equals(old.reset_index(drop=True))
    assert an.match_games(espn.iloc[0:0], ang).empty


# ---------------------------------------------------------------------------------- run_daily speed-ups (same results)
def test_fetch_circuit_breaker_skips_dead_host_and_uses_stale_cache(tmp_path, monkeypatch):
    import gzip
    import json

    import requests

    from betting_model import fetch
    monkeypatch.setattr(fetch, "CACHE", tmp_path)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    fetch._HOST_FAILS.clear()
    fetch._HOST_NOTED.clear()
    fetch.FAILURES.clear()
    calls = []

    def boom(url, **k):
        calls.append(url)
        raise requests.exceptions.ConnectTimeout("slow")
    monkeypatch.setattr(fetch.requests, "get", boom)
    stale = fetch._cache_path("https://dead.example/x?n=9", "ns")
    with gzip.open(stale, "wt") as f:
        json.dump({"stale": True}, f)
    for i in range(6):
        fetch.get_json(f"https://dead.example/x?n={i}", "ns", max_age_s=1)
    assert len(calls) == fetch.BREAKER_MAX                       # then the host is skipped, no more waiting
    assert fetch.get_json("https://dead.example/x?n=9", "ns", max_age_s=0) == {"stale": True}
    fetch._HOST_FAILS.clear()
    fetch._HOST_NOTED.clear()
    fetch.FAILURES.clear()


def test_http_errors_do_not_trip_the_breaker(monkeypatch):
    from betting_model import fetch
    fetch._HOST_FAILS.clear()
    for _ in range(10):
        fetch.note_host("https://ok.example/a", False)
    assert not fetch.host_down("https://ok.example/b")


def test_summarise_cache_matches_uncached(tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(an, "_summary_cache_path", lambda: tmp_path / "s.pkl")
    rows = []
    for gid, an_id in ((1, 11), (2, 12)):
        for bk, (sp, mlh, mla) in {68: (-1.5, -380, 300), 69: (-1.5, -390, 310), 75: (-1.5, -385, 305), 30: (-1.5, -300, 250)}.items():
            rows.append({"an_id": an_id, "an_start": "2026-12-09T00:00:00Z", "an_home": "A", "an_away": "B", "book_id": bk,
                         "book": an.BOOKS[bk], "spread_home": sp - gid * 0.5, "spread_odds_home": 150, "spread_odds_away": -180,
                         "ml_home": mlh, "ml_away": mla, "total": 6.0, "over_odds": -110, "under_odds": -110})
    lines = pd.DataFrame(rows)
    m = pd.DataFrame({"game_id": [1, 2], "an_id": [11, 12], "an_swapped": [False, True], "match_score": [2.0, 2.0]})
    plain = an.summarise(lines, m, use_cache=False)
    cold = an.summarise(lines, m)
    warm = an.summarise(lines, m)
    assert (tmp_path / "s.pkl").exists()
    assert plain.equals(cold) and plain.equals(warm) and len(plain) == 2
    lines2 = lines.copy()
    lines2.loc[lines2.book_id == 68, "ml_home"] = -200        # changed input -> recomputed, not served stale
    assert not an.summarise(lines2, m).equals(plain)
    assert an.summarise(lines2, m).equals(an.summarise(lines2, m, use_cache=False))
