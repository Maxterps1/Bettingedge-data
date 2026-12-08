"""A sport with no priced market rows must not crash run_daily (KeyError: 'ev_best', Dec 7 2026)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from betting_model.edges import flag  # noqa: E402


def test_flag_empty_frame_without_columns_has_ev_best():
    mk = flag(pd.DataFrame([]), "ncaab")
    assert "ev_best" in mk.columns and "flagged" in mk.columns
    fl = mk[mk.flagged.astype(bool)].sort_values("ev_best", ascending=False)
    assert fl.empty


def test_flag_empty_frame_with_columns_keeps_them():
    mk = flag(pd.DataFrame(columns=["sport", "ev_best", "model_minus_market"]), "nba")
    assert {"ev_best", "flagged", "confidence"} <= set(mk.columns)
    assert mk[mk.flagged.astype(bool)].sort_values("ev_best", ascending=False).empty


def test_empty_and_nonempty_concat_keeps_ev_best():
    empty = flag(pd.DataFrame([]), "nhl")
    full = flag(pd.DataFrame([{"sport": "nba", "market": "spread", "model_minus_market": 1.0, "p_model_raw": 0.55,
                               "p_market_fair": 0.5, "price": -110, "ev_best": 0.04, "warnings": ""}]), "nba")
    allm = pd.concat([empty, full], ignore_index=True)
    assert "ev_best" in allm.columns and len(allm) == 1
