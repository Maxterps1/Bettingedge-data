"""The bettingedge.grok.me parser fails soft and reads the saved public page layout."""
from pathlib import Path

import pytest

from betting_model.site import parse_game_page

AUDIT = Path("/workspace/site-audit/g_game_nba_401910086.html")


def test_parse_garbage_is_soft():
    d = parse_game_page("<html><body>totally different layout</body></html>")
    assert d["site_spread_home"] is None and d["site_total"] is None


@pytest.mark.skipif(not AUDIT.exists(), reason="saved site page not available")
def test_parse_saved_nba_page():
    d = parse_game_page(AUDIT.read_text())
    assert (d["away_abbr"], d["home_abbr"]) == ("WSH", "MIA")
    assert d["site_spread_home"] == -10.5 and d["site_total"] == 230.5
    assert d["site_ml_home"] == -478 and d["site_feed_proj_home"] == 0.76
