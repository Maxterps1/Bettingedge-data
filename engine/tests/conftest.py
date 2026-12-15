"""Shared test isolation: tests never read the live self-learning rules file and the watchdog makes no network calls."""
import pytest


@pytest.fixture(autouse=True)
def _isolate_learning(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("LOCKSAI_LEARNED_RULES", str(tmp_path_factory.getbasetemp() / "no_learned_rules.json"))
    monkeypatch.setenv("WATCHDOG_NO_NET", "1")
