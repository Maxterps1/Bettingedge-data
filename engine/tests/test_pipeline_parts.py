"""Tests for market consensus, CLV translation, settlement and ratings mechanics (synthetic data, no network)."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from betting_model import actionnetwork as an
from betting_model.betlog import _translate, settle_bet
from betting_model.config import SPORTS
from betting_model.odds import no_vig
from betting_model.pipeline import resolve_market
from betting_model.ratings import RidgeRatings, add_rest


def _an_rows():
    base = {"an_id": 1, "an_start": "2026-12-04T00:30:00Z", "an_status": "scheduled", "an_home": "Miami Heat",
            "an_away": "Washington Wizards"}
    books = [(68, -10.5, -110, -110), (69, -10.5, -105, -115), (71, -10.5, -109, -113), (75, -11.5, -102, -120),
             (30, -11.5, -110, -110)]
    return pd.DataFrame([{**base, "book_id": b, "book": an.BOOKS[b], "spread_home": s, "spread_odds_home": h,
                          "spread_odds_away": a, "ml_home": -450, "ml_away": 360, "total": 230.5,
                          "over_odds": -110, "under_odds": -110} for b, s, h, a in books])


def test_consensus_line_median_fair_and_best_price():
    rows = _an_rows()
    m = pd.DataFrame([{"game_id": "g1", "an_id": 1, "an_swapped": False, "match_score": 2.0}])
    s = an.summarise(rows, m).iloc[0]
    assert s.an_books == 4                       # the 'Open' feed is not a real book
    assert s.an_spread_home == -10.5             # most common line among real books
    assert s.an_open_spread_home == -11.5
    fair = sorted(no_vig(h, a)[0] for h, a in [(-110, -110), (-105, -115), (-109, -113)])[1]
    assert s.an_spread_p_home == pytest.approx(fair)
    assert s.best_spread_home_odds == -105 and s.best_spread_home_book == "FanDuel"
    assert s.best_spread_away_odds == -110 and s.best_spread_away_book == "DraftKings"


def test_swapped_orientation_flips_home_away():
    rows = _an_rows()
    m = pd.DataFrame([{"game_id": "g1", "an_id": 1, "an_swapped": True, "match_score": 2.0}])
    s = an.summarise(rows, m).iloc[0]
    assert s.an_spread_home == 10.5
    assert s.an_ml_p_home < 0.5


def test_resolve_market_prefers_consensus_then_falls_back():
    g = pd.DataFrame([
        {"an_books": 5, "an_spread_home": -3.5, "an_spread_odds_home": -108, "an_spread_odds_away": -112,
         "an_spread_p_home": 0.505, "dk_spread_home": -4.0, "dk_spread_odds_home": -110, "dk_spread_odds_away": -110,
         "dk_ml_home": -170, "dk_ml_away": 145, "dk_total": 220, "dk_over_odds": -110, "dk_under_odds": -110},
        {"an_books": 1, "an_spread_home": np.nan, "dk_spread_home": 2.5, "dk_spread_odds_home": -105,
         "dk_spread_odds_away": -115, "dk_ml_home": 120, "dk_ml_away": -140, "dk_total": 210, "dk_over_odds": -110,
         "dk_under_odds": -110},
    ])
    r = resolve_market(g)
    assert r.loc[0, "spread_home"] == -3.5 and r.loc[0, "p_spread_home_mkt"] == pytest.approx(0.505)
    assert r.loc[1, "spread_home"] == 2.5 and r.loc[1, "market_source"] == "ESPN DraftKings"
    assert r.loc[1, "p_spread_home_mkt"] == pytest.approx(no_vig(-105, -115)[0])


def test_clv_translation_is_monotone():
    # fair 50% at -3.5; taking -2.5 must be better than 50%, taking -4.5 worse
    assert _translate(0.5, -3.5, -2.5, 12.0, "spread") > 0.5
    assert _translate(0.5, -3.5, -4.5, 12.0, "spread") < 0.5
    assert _translate(0.5, -3.5, -3.5, 12.0, "spread") == pytest.approx(0.5, abs=1e-6)


def test_settle_bet():
    g = pd.Series({"completed": True, "home_score": 110, "away_score": 100, "home_name": "Miami Heat", "home": "Miami",
                   "home_abbr": "MIA"})
    b = pd.Series({"side": "Miami Heat", "market": "spread", "line": -10.0, "price": -110, "stake": 1.0})
    assert settle_bet(b, g) == ("push", 0.0)
    b["line"] = -9.5
    assert settle_bet(b, g)[0] == "win" and settle_bet(b, g)[1] == pytest.approx(100 / 110)
    b2 = pd.Series({"side": "Over", "market": "total", "line": 215.5, "price": 100, "stake": 2.0})
    assert settle_bet(b2, g) == ("loss", -2.0)


def test_ridge_recovers_known_ratings():
    rng = np.random.default_rng(0)
    teams = [str(i) for i in range(8)]
    true = {t: v for t, v in zip(teams, np.linspace(-6, 6, 8))}
    rows, d0 = [], dt.date(2026, 11, 1)
    for k in range(600):
        h, a = rng.choice(teams, 2, replace=False)
        margin = true[h] - true[a] + 3 + rng.normal(0, 8)
        rows.append({"game_id": str(k), "date": (d0 + dt.timedelta(days=k // 8)).isoformat(),
                     "start_utc": f"{(d0 + dt.timedelta(days=k // 8)).isoformat()}T00:00:{k % 60:02d}+00:00",
                     "home_id": h, "away_id": a, "neutral": False, "completed": True,
                     "home_score": 100 + margin / 2, "away_score": 100 - margin / 2})
    df = add_rest(pd.DataFrame(rows))
    cfg = SPORTS["nba"]
    m = RidgeRatings(cfg, "2026-11-01", half_life=1000, ridge=1).fit(df, dt.date(2027, 1, 1))
    est = {t: sum(m.team_rating(t)) for t in teams}  # off + def(as conceded) -> net uses off - def
    net = {t: m.team_rating(t)[0] - m.team_rating(t)[1] for t in teams}
    corr = np.corrcoef([true[t] for t in teams], [net[t] for t in teams])[0, 1]
    assert corr > 0.95
    assert 1.5 < m.summary()["home_edge"] < 4.5


def test_outlier_quote_excluded_from_best_price():
    """A mis-keyed +650 over (every other book near -105) must not become the 'best price'."""
    from betting_model.actionnetwork import _sane_quotes
    keep = _sane_quotes([-105, -110, -102, 650], [-115, -110, -118, -1000])
    assert keep == [True, True, True, False]
