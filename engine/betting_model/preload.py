
"""Preload every sport's full history in parallel into the daily run's shared cache."""
from __future__ import annotations

import datetime as dt
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

from . import run_cache

ROOT = Path(__file__).resolve().parent.parent


def worker(sport: str, day: str, full: bool) -> int:
    from .config import FOOTBALL, LOOKAHEAD_DAYS, SPORTS
    from . import fetch
    rc = run_cache.active()
    if rc is None:
        return 1
    today = dt.date.fromisoformat(day)
    code = 0
    try:
        from .pipeline import load_sport
        from .ratings import add_rest
        from .model import load_params
        horizons = [None]
        if full:
            n = LOOKAHEAD_DAYS.get(sport, 2)
            if sport in FOOTBALL:
                n = max(7, n)
            else:
                n = n - 1
            if n > 1:
                horizons.append(n)
        for i, ahead in enumerate(horizons):
            base = load_sport(sport, today) if ahead is None else load_sport(sport, today, ahead=ahead)
            if base.empty:
                continue
            games = add_rest(base)
            prm = load_params(sport)
            try:
                if sport not in FOOTBALL:
                    fac = {k: v for k, v in (prm.get("factors") or {}).items() if v.get("adopted")}
                    if fac:
                        from .factors import team_factors
                        team_factors(games)
                    from . import injuries, players
                    ip = injuries.load_injury_params(sport)
                    pg = players.load(sport)
                    if not pg.empty:
                        hl = prm.get("half_life", SPORTS[sport].half_life_days)
                        past = games[games.date < day]
                        injuries.history_features(sport, past, pg, hl, ip.get("repl_mult"))
                        injuries.calibrated_status_probs(sport, pg, games)
                elif i == len(horizons) - 1:
                    pass
            except Exception as e:
                print(f"preload features {sport}: {e!r}; daily run will recompute", file=sys.stderr)
    except Exception as e:
        print(f"preload {sport}: {e!r}; daily run will load it normally", file=sys.stderr)
        code = 1
    finally:
        with open(rc / f"preload-{sport}.data", "wb") as f:
            pickle.dump({"successes": dict(fetch.SUCCESSES), "failures": list(fetch.FAILURES)}, f)
    return code


def preload(sports: list[str], today: dt.date, full: bool = True) -> None:
    rc = run_cache.active()
    sports = list(dict.fromkeys(sports))
    if rc is None or len(sports) < 2:
        return
    from .config import SPORTS
    from . import fetch
    sports = [s for s in sports if s in SPORTS]
    cpus = os.cpu_count() or 1
    limit = max(1, min(len(sports), cpus, 5))
    if limit < 2:
        return
    # Start the largest sports first to shorten the whole preload.
    priority = {"ncaab": 0, "nba": 1, "nhl": 2, "ncaaf": 3, "nfl": 4}
    queue = sorted(sports, key=lambda s: priority.get(s, 9))
    running = {}
    done = []
    t0 = time.time()

    def collect(sport, proc):
        path = rc / f"preload-{sport}.data"
        try:
            with open(path, "rb") as f:
                meta = pickle.load(f)
            for k, v in meta["successes"].items():
                fetch.SUCCESSES[k] = fetch.SUCCESSES.get(k, 0) + v
            for failure in meta["failures"]:
                if failure not in fetch.FAILURES:
                    fetch.FAILURES.append(failure)
        except (OSError, EOFError, pickle.PickleError):
            pass
        done.append(sport)

    try:
        while queue or running:
            while queue and len(running) < limit:
                sport = queue.pop(0)
                args = [sys.executable, "-m", "betting_model.preload", sport, today.isoformat(), "1" if full else "0"]
                running[sport] = subprocess.Popen(args, cwd=str(ROOT))
            time.sleep(0.2)
            for sport, proc in list(running.items()):
                if proc.poll() is not None:
                    running.pop(sport)
                    collect(sport, proc)
            if time.time() - t0 > 180:
                print("parallel preload exceeded 180 s; continuing with normal loading", file=sys.stderr)
                for sport, proc in list(running.items()):
                    proc.terminate()
                for sport, proc in list(running.items()):
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    running.pop(sport)
                    collect(sport, proc)
                break
    finally:
        for sport, proc in running.items():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    print(f"Preloaded sport history in parallel: {', '.join(sorted(done))} ({time.time() - t0:.1f} s)", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(worker(sys.argv[1], sys.argv[2], sys.argv[3] == "1"))
