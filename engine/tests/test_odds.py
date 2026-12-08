import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from betting_model.odds import (american_to_decimal, decimal_to_american, expected_value, implied_prob,
                                kelly_fraction, no_vig, overround, parse_american, suggested_stake)
from betting_model.probability import HockeyGame, hockey_over, normal_cover, normal_win_prob


def test_american_decimal_roundtrip():
    assert american_to_decimal(-110) == pytest.approx(1.909090909)
    assert american_to_decimal(150) == pytest.approx(2.5)
    assert american_to_decimal(100) == pytest.approx(2.0)
    for a in (-500, -110, 100, 120, 450):
        assert decimal_to_american(american_to_decimal(a)) == pytest.approx(a)
    with pytest.raises(ValueError):
        american_to_decimal(50)


def test_implied_and_no_vig():
    assert implied_prob(-110) == pytest.approx(0.5238, abs=1e-4)
    a, b = no_vig(-110, -110)
    assert a == pytest.approx(0.5) and b == pytest.approx(0.5)
    a, b = no_vig(-478, 368)
    assert a + b == pytest.approx(1.0)
    assert a == pytest.approx((478 / 578) / (478 / 578 + 100 / 468))
    assert overround(-110, -110) == pytest.approx(0.0476, abs=1e-4)


def test_ev():
    assert expected_value(0.5, 100) == pytest.approx(0.0)
    assert expected_value(0.5238095, -110) == pytest.approx(0.0, abs=1e-6)
    assert expected_value(0.55, -110) == pytest.approx(0.55 * 100 / 110 - 0.45)
    # pushes return stake
    assert expected_value(0.5, 100, p_push=0.1) == pytest.approx(0.5 - 0.4)


def test_kelly():
    # even money, 55%: f = (1*0.55 - 0.45)/1 = 0.10
    assert kelly_fraction(0.55, 100) == pytest.approx(0.10)
    assert kelly_fraction(0.45, 100) == 0.0
    # -110, 55%: b = 0.909; f = (0.909*0.55-0.45)/0.909
    b = 100 / 110
    assert kelly_fraction(0.55, -110) == pytest.approx((b * 0.55 - 0.45) / b)
    assert suggested_stake(0.55, 100) == pytest.approx(0.02)  # quarter Kelly 2.5% capped at 2%
    assert suggested_stake(0.53, 100, kelly_mult=0.25, cap=0.05) == pytest.approx(0.25 * 0.06)


def test_parse_american():
    assert parse_american("+125") == 125
    assert parse_american("-110") == -110
    assert parse_american("EVEN") == 100
    assert parse_american(None) is None


def test_normal_cover():
    w, p = normal_cover(0.0, 0.5, 12)
    assert w > 0.5 and p == 0
    w, p = normal_cover(3.0, -3.0, 12)  # integer line -> push mass
    assert p > 0 and w + p < 1
    assert normal_win_prob(0, 12) == pytest.approx(0.5)


def test_hockey_probabilities_sum():
    g = HockeyGame(3.2, 2.8, 0.52, 0.2)
    assert sum(g.reg.values()) == pytest.approx(1.0, abs=1e-4)
    pl, push = g.p_home_cover(-1.5)
    plus, _ = g.p_home_cover(1.5)
    assert push == 0
    assert pl < g.p_home_ml() < plus
    away_plus = 1 - pl  # away +1.5 is the complement of home -1.5
    assert away_plus == pytest.approx(1 - pl)
    o, pu = hockey_over(3.2, 2.8, 6.5)
    assert 0.3 < o < 0.7 and pu == 0
    o6, p6 = hockey_over(3.2, 2.8, 6.0)
    assert p6 > 0
