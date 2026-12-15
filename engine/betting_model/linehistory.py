"""Local line-history store for the monitor: history/lines.sqlite.

snaps : one row per (run time, game, book) with spread/total/moneyline and prices
cons  : one row per (run time, game) with the consensus line, opener and public splits
"""
from __future__ import annotations

import sqlite3

import pandas as pd

from .config import ROOT

DB = ROOT / "history" / "lines.sqlite"
CONS_COLS = ["ts", "sport", "an_id", "start_utc", "home", "away", "status", "n_books", "spread_home", "spread_odds_home",
             "spread_odds_away", "total", "p_home", "ml_home", "ml_away", "open_spread_home", "open_total", "open_p_home",
             "open_ml_home", "open_ml_away", "spread_tickets_home", "spread_money_home", "ml_tickets_home",
             "ml_money_home", "total_over_tickets", "total_over_money"]
BOOK_COLS = ["ts", "sport", "an_id", "book", "spread_home", "spread_odds_home", "spread_odds_away", "ml_home", "ml_away",
             "total", "over_odds", "under_odds"]


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute(f"CREATE TABLE IF NOT EXISTS cons ({', '.join(CONS_COLS)}, PRIMARY KEY (ts, sport, an_id))")
    con.execute(f"CREATE TABLE IF NOT EXISTS snaps ({', '.join(BOOK_COLS)}, PRIMARY KEY (ts, sport, an_id, book))")
    con.execute("CREATE INDEX IF NOT EXISTS cons_game ON cons (sport, an_id, ts)")
    con.execute("CREATE INDEX IF NOT EXISTS snaps_game ON snaps (sport, an_id, ts)")
    return con


def rows_for(ts: str, snaps: list[dict]) -> tuple[list, list]:
    """(cons rows, per-book rows) for one snapshot run, in CONS_COLS / BOOK_COLS order."""
    crow, brow = [], []
    for s in snaps:
        crow.append([ts] + [s.get(c) for c in CONS_COLS[1:]])
        for bk, b in s.get("books", {}).items():
            brow.append([ts, s["sport"], s["an_id"], int(bk)] + [b.get(c) for c in BOOK_COLS[4:]])
    return crow, brow


def store(ts: str, snaps: list[dict]) -> None:
    con = connect()
    crow, brow = rows_for(ts, snaps)
    con.executemany(f"INSERT OR REPLACE INTO cons VALUES ({','.join('?' * len(CONS_COLS))})", crow)
    con.executemany(f"INSERT OR REPLACE INTO snaps VALUES ({','.join('?' * len(BOOK_COLS))})", brow)
    con.commit()
    con.close()


def first_cons(sport: str, an_id: int) -> dict | None:
    con = connect()
    df = pd.read_sql("SELECT * FROM cons WHERE sport=? AND an_id=? ORDER BY ts LIMIT 1", con, params=[sport, an_id])
    con.close()
    return None if df.empty else df.iloc[0].to_dict()


def previous_books(sport: str, an_id: int, before_ts: str) -> dict[int, dict]:
    con = connect()
    t = con.execute("SELECT MAX(ts) FROM snaps WHERE sport=? AND an_id=? AND ts<?", (sport, an_id, before_ts)).fetchone()[0]
    if not t:
        con.close()
        return {}
    df = pd.read_sql("SELECT * FROM snaps WHERE sport=? AND an_id=? AND ts=?", con, params=[sport, an_id, t])
    con.close()
    out = {int(r.book): r._asdict() for r in df.itertuples(index=False)}
    try:   # older rows may hold a side-swapped moneyline: blank it so it never feeds a move comparison
        from .actionnetwork import drop_reversed_moneylines
        drop_reversed_moneylines(out, sport, f"an_id {an_id}", record=False)
    except Exception:
        pass
    return out


def history(sport: str, an_id: int) -> pd.DataFrame:
    con = connect()
    df = pd.read_sql("SELECT * FROM cons WHERE sport=? AND an_id=? ORDER BY ts", con, params=[sport, an_id])
    con.close()
    return df
