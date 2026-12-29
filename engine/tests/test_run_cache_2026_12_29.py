import os
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd

from betting_model import run_cache

ROOT = Path(__file__).resolve().parents[1]


def test_cache_is_shared_with_child_and_returns_independent_values(tmp_path, monkeypatch):
    monkeypatch.setenv(run_cache.ENV, str(tmp_path))

    def load(sport, ahead=1):
        calls.append(sport)
        return pd.DataFrame({"a": [1, 2]})

    load.__module__ = "testmod"
    calls = []
    cached = run_cache.shared(load)
    first = cached("nba")
    first.loc[0, "a"] = 99
    second = cached(sport="nba", ahead=1)
    assert second.loc[0, "a"] == 1
    second.loc[0, "a"] = 88
    assert cached("nba").loc[0, "a"] == 1
    assert calls == ["nba"]
    cached("nba", ahead=7)
    assert calls == ["nba", "nba"]

    # A separate process reuses the same stored result.
    from betting_model import injuries
    monkeypatch.setenv(run_cache.ENV, str(tmp_path))
    code = """
import os
from betting_model import injuries
import pandas as pd
g=pd.DataFrame(columns=["game_id","date","start_utc"])
p=pd.DataFrame(columns=["game_id","team_id","player_id","name","dnp","minutes","gmsc","sa","saves","goalie"])
injuries.history_features("nba",g,p,45)
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)
    stats = run_cache.summary()
    assert stats["reused"] >= 3

    monkeypatch.delenv(run_cache.ENV)
    cached("nba")
    assert calls == ["nba", "nba", "nba"]


def test_changed_history_and_corrupt_cache_recompute(tmp_path, monkeypatch):
    monkeypatch.setenv(run_cache.ENV, str(tmp_path))
    calls = []

    def calc(frame):
        calls.append(1)
        return int(frame["x"].sum())

    f = run_cache.shared(calc)
    assert f(pd.DataFrame({"x": [1]})) == 1
    assert f(pd.DataFrame({"x": [2]})) == 2
    for p in tmp_path.glob("*.pkl"):
        p.write_bytes(b"broken")
    assert f(pd.DataFrame({"x": [1]})) == 1
    assert len(calls) == 3


def test_injury_state_can_be_shared():
    from betting_model.injuries import Availability
    state = Availability("nhl", 45)
    state.pr["p"][0] = 3
    restored = pickle.loads(pickle.dumps(state))
    assert restored.pr["p"][0] == 3
    assert restored.gk["new"] == [0.0, 0.0]
    assert restored.returns["new"] == [0, 0]


def test_daily_cache_is_removed_at_exit():
    code = """
from betting_model import run_cache
run_cache.start()
print(run_cache.active())
"""
    out = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True).strip()
    assert "locksai-run-cache-" in out
    assert not Path(out).exists()
