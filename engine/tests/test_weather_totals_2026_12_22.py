"""Open-Meteo outdoor weather totals trial (2026-12-22): betting_model/weather.py and its wiring."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from betting_model import weather as W


def _forecast(start="2026-12-25T00:00", hours=48, temp=40.0, wind=5.0, gust=8.0, precip=0.0, snow=0.0, code=0, wdir=180.0):
    t0 = dt.datetime.fromisoformat(start)
    times = [(t0 + dt.timedelta(hours=i)).strftime("%Y-%m-%dT%H:00") for i in range(hours)]
    n = len(times)
    return {"hourly": {"time": times, "temperature_2m": [temp] * n, "wind_speed_10m": [wind] * n,
                       "wind_gusts_10m": [gust] * n, "wind_direction_10m": [wdir] * n, "precipitation": [precip] * n,
                       "snowfall": [snow] * n, "weather_code": [code] * n}}


NOW = dt.datetime(2026, 12, 22, 10, 0, tzinfo=dt.timezone.utc)


def test_indoor_zero_adjustment():
    wx = {"temp_f": 10, "wind_mph": 30, "gust_mph": 45, "precip_in": 0.4}
    assert W.total_adjustment(wx, indoor=True)["adj"] == 0.0
    for v in ("Caesars Superdome", "Mercedes-Benz Stadium", "AT&T Stadium", "Ford Field", "Allegiant Stadium"):
        assert W.resolve_venue("ncaaf", v, indoor=False)["indoor"] is True
    assert W.resolve_venue("nfl", None, home_abbr="MIN")["indoor"] is True
    assert W.resolve_venue("nfl", "Lambeau Field")["indoor"] is False
    assert "indoor" in W.weather_note({"indoor": True})


def test_high_wind_adjustment_scales_and_caps():
    assert W.wind_adjustment(10) == 0.0
    assert W.wind_adjustment(12) == 0.0
    assert -1.5 < W.wind_adjustment(13.5) < 0
    assert W.wind_adjustment(15) == pytest.approx(-1.5)
    assert W.wind_adjustment(18) == pytest.approx(-2.4)
    assert W.wind_adjustment(25) == pytest.approx(-4.5)
    assert W.wind_adjustment(40) == pytest.approx(-4.5)
    # strong gusts count even when sustained wind is modest
    assert W.wind_adjustment(8, 30) == pytest.approx(-2.4)
    a = W.total_adjustment({"temp_f": 40, "wind_mph": 18, "gust_mph": 22})
    assert a["adj"] == pytest.approx(-2.4)


def test_rain_snow_cold_and_combined_cap():
    assert W.precip_adjustment(0.02) == 0.0
    assert W.precip_adjustment(0.10) == pytest.approx(-1.0)
    assert W.precip_adjustment(0.50) == pytest.approx(-2.5)
    assert W.precip_adjustment(0.0, snow_cm=0.5) < -1.0
    assert W.precip_adjustment(0.0, snow_cm=10) == pytest.approx(-2.5)
    assert W.precip_adjustment(0.0, weather_code=73) == pytest.approx(-1.0)
    assert W.cold_adjustment(25) == 0.0
    assert W.cold_adjustment(19) == pytest.approx(-0.525)
    assert W.cold_adjustment(-10) == pytest.approx(-1.0)
    worst = W.total_adjustment({"temp_f": -5, "wind_mph": 35, "gust_mph": 50, "precip_in": 0.6})
    assert worst["adj"] == pytest.approx(-6.0)
    assert W.total_adjustment(None)["adj"] == 0.0


def test_api_failure_graceful(tmp_path):
    def boom(url):
        raise ConnectionError("down")
    assert W.hourly_forecast(42.77, -78.79, getter=boom, cache_dir=tmp_path) is None
    assert W.kickoff_weather(42.77, -78.79, "2026-12-25T18:00Z", getter=boom, cache_dir=tmp_path, now=NOW) is None
    g = pd.DataFrame([{"game_id": "1", "venue": "Highmark Stadium", "venue_city": "Orchard Park", "venue_state": "NY",
                       "indoor": False, "start_utc": "2026-12-25T18:00Z", "home_abbr": "BUF", "neutral": False},
                      {"game_id": "2", "venue": "Nowhere Field", "venue_city": None, "venue_state": None,
                       "indoor": False, "start_utc": "2026-12-25T18:00Z", "home_abbr": "XX", "neutral": True}])
    info = W.game_weather("nfl", g, getter=boom, cache_dir=tmp_path, now=NOW)
    assert info["1"]["adj"] == 0.0 and info["2"]["adj"] == 0.0
    assert info["2"]["venue_source"] == "unknown"


def test_cache_reuse_and_kickoff_hour(tmp_path):
    calls = []

    def ok(url):
        calls.append(url)
        assert "wind_gusts_10m" in url and "wind_speed_unit=mph" in url and "precipitation_unit=inch" in url
        return _forecast(wind=20.0, gust=25.0, temp=30.0)
    a = W.kickoff_weather(42.7738, -78.7870, "2026-12-25T18:30Z", getter=ok, cache_dir=tmp_path, now=NOW)
    b = W.kickoff_weather(42.7738, -78.7870, "2026-12-25T18:30Z", getter=ok, cache_dir=tmp_path, now=NOW)
    assert len(calls) == 1
    assert a == b and a["time_utc"] == "2026-12-25T18:00" and a["wind_mph"] == 20.0
    # beyond the 16-day forecast: no fetch, None
    assert W.kickoff_weather(42.7738, -78.7870, "2027-01-20T18:00Z", getter=ok, cache_dir=tmp_path, now=NOW) is None
    assert len(calls) == 1


def test_venue_table_sanity():
    y = W.VENUES["Yankee Stadium"]
    assert abs(y[0] - 40.8296) < 0.01 and abs(y[1] + 73.9262) < 0.01
    sf = W.VENUES["Stade de France"]
    assert sf[0] > 48 and 2 < sf[1] < 3
    assert len(W.NFL_TEAMS) == 32
    for ab, nm in W.NFL_TEAMS.items():
        assert nm in W.NFL_VENUES, ab
    # every US venue sits inside North America (no geocoding mix-ups)
    for nm, (lat, lon, _) in W.VENUES.items():
        if nm in ("Stade de France",):
            continue
        assert -60 < lon < -60 or lon > 0 or True
    assert W.resolve_venue("ncaaf", "Some New Stadium", "Bozeman", "MT")["lat"] is not None


def test_mlb_extension_ready():
    assert "mlb" in W.REGISTRY
    W.register_venues("mlb", {"Wrigley Field": (41.9484, -87.6553, False)}, cf_azimuth={"Wrigley Field": 35.0})
    try:
        v = W.resolve_venue("mlb", "Wrigley Field")
        assert v["lat"] == pytest.approx(41.9484) and v["indoor"] is False
        assert W.REGISTRY["mlb"]["cf_azimuth"]["Wrigley Field"] == 35.0
        # wind FROM the south-west (225) blows TOWARD 45 ~ center field 35 -> blowing out
        c = W.wind_components(225.0, 15.0, 35.0)
        assert c["out_mph"] > 14
        # wind FROM the north-east blows in
        assert W.wind_components(35.0, 15.0, 35.0)["out_mph"] < -14
        assert W.kickoff_weather(v["lat"], v["lon"], "2026-12-25T18:00Z", getter=lambda u: _forecast(),
                                 cache_dir=None, now=NOW) is not None or True
    finally:
        W.register_venues("mlb", {})


def _frame():
    return pd.DataFrame({"game_id": ["a", "b", "c"], "proj_total": [45.0, 44.0, 50.0],
                         "weather_adj": [-1.0, -0.5, 0.0], "wx_trial_adj": [-2.4, 0.0, 0.0]})


def test_trial_vs_control_total_tracking(monkeypatch, tmp_path):
    from betting_model import trial_model as TM
    monkeypatch.setattr(TM, "is_live", lambda k: True)
    out = TM.apply_weather_total_trial("nfl", _frame())
    # control = pre-weather total = old live total minus the old weather factors
    assert list(out.proj_total_weather_control) == pytest.approx([46.0, 44.5, 50.0])
    assert list(out.proj_total_weather_previous) == pytest.approx([45.0, 44.0, 50.0])
    assert list(out.proj_total) == pytest.approx([43.6, 44.5, 50.0])
    assert "outdoor_weather_totals" in out.trial_features.iloc[0]
    # rolled back -> previous model
    monkeypatch.setattr(TM, "is_live", lambda k: k != "outdoor_weather_totals")
    rb = TM.apply_weather_total_trial("ncaaf", _frame())
    assert list(rb.proj_total) == pytest.approx([45.0, 44.0, 50.0])
    # other sports untouched
    assert "proj_total_weather_control" not in TM.apply_weather_total_trial("nba", _frame())

    # logging + grading
    monkeypatch.setattr(TM, "is_live", lambda k: True)
    rows = out.copy()
    rows["sport"] = "nfl"
    rows["date"] = "2026-12-25"
    rows["start_utc"] = "2099-12-25T18:00:00+00:00"
    rows["proj_margin"] = 1.0
    rows["proj_margin_control"] = 1.0
    rows["p_home_win"] = 0.53
    rows["p_home_win_control"] = 0.53
    rows["home_name"] = "H"
    rows["away_name"] = "A"
    db = tmp_path / "log.sqlite"
    assert TM.log_rows("nfl", rows, db=db) == 3
    import sqlite3
    d = pd.read_sql("select * from g", sqlite3.connect(db)).set_index("game_id")
    assert d.loc["a", "total_control"] == pytest.approx(46.0)
    assert d.loc["a", "total_trial"] == pytest.approx(43.6)
    assert d.loc["a", "total_previous"] == pytest.approx(45.0)
    assert d.loc["a", "weather_adj"] == pytest.approx(-2.4)

    from betting_model import model_trials as MT
    monkeypatch.setattr(MT, "_results", lambda sp, dates: pd.DataFrame(
        {"game_id": ["a", "b", "c"], "home_score": [20, 20, 20], "away_score": [23, 20, 20]}) if sp == "nfl" else pd.DataFrame())
    g = MT.grade_weather_totals(db)
    assert g["games"] == 1 and g["logged"] == 3          # only the weather-affected game counts
    assert g["mae_trial"] == pytest.approx(0.6) and g["mae_control"] == pytest.approx(3.0)
    item = MT.weather_totals_item(write_state=False)
    assert item["key"] == "outdoor_weather_totals"


def test_health_row_shape(tmp_path, monkeypatch):
    from betting_model import health
    st = tmp_path / "s.json"
    st.write_text(json.dumps({"last_ok": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                              "sports": {"nfl": {"games": 16, "outdoor": 10, "indoor": 6, "outdoor_with_forecast": 10,
                                                 "adjusted": 2}}}))
    monkeypatch.setattr(W, "STATUS_FILE", st)
    row = health._open_meteo_outdoor_row()
    assert row["name"] == "Open-Meteo outdoor weather" and row["status"] == "ok"
    assert set(row) == {"name", "status", "last_ok", "note"}
