#!/usr/bin/env python3
"""Bet log CLI.

  python bets.py add --date 2026-12-03 --sport nba --game-id 401910086 --market spread \
        --side "Miami Heat" --line -10.5 --price -110 --stake 1
  python bets.py update            # fill closing lines + results from ESPN
  python bets.py report [--kind real|paper]
  python bets.py list
"""
import argparse
import datetime as dt
import logging

import pandas as pd

from betting_model import betlog
from betting_model.pipeline import load_sport

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
a = sub.add_parser("add")
a.add_argument("--date", required=True); a.add_argument("--sport", required=True, choices=["nba", "nhl", "ncaab", "nfl", "ncaaf"])
a.add_argument("--game-id", default=""); a.add_argument("--matchup", default="")
a.add_argument("--market", required=True, choices=["spread", "puck line", "moneyline", "total"])
a.add_argument("--side", required=True, help="team display name as in the report, or Over/Under")
a.add_argument("--line", type=float, default=None); a.add_argument("--price", type=float, required=True)
a.add_argument("--stake", type=float, default=1.0); a.add_argument("--kind", default="real", choices=["real", "paper"])
a.add_argument("--note", default="")
sub.add_parser("update")
r = sub.add_parser("report"); r.add_argument("--kind", default=None)
ls = sub.add_parser("list"); ls.add_argument("--kind", default="real", choices=["real", "paper"])
args = ap.parse_args()
logging.basicConfig(level=logging.WARNING)

if args.cmd == "add":
    i = betlog.add_bet(args.date, args.sport, args.game_id, args.matchup, args.market, args.side, args.line,
                       args.price, args.stake, args.kind, note=args.note)
    print("logged bet id", i)
elif args.cmd == "update":
    # Include sports that only have private real bets.
    sport_set = set()
    for kind in ("paper", "real"):
        con = betlog.connect(kind)
        sport_set.update(s for (s,) in con.execute("SELECT DISTINCT sport FROM bets"))
        con.close()
    sports = sorted(sport_set)
    today = dt.date.today()
    gs = {s: load_sport(s, today) for s in sports}
    print("updated", betlog.update(gs), "bets")
    print(betlog.report())
elif args.cmd == "report":
    print(betlog.report(args.kind))
elif args.cmd == "list":
    print(pd.read_sql("SELECT * FROM bets", betlog.connect(args.kind)).to_string())
