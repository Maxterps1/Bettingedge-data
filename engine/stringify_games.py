"""Rewrite games.json in the plain-text layout the bettingedge site expects (strings, 'Away at Home')."""
import json, sys
p = sys.argv[1]
d = json.load(open(p))
out = []
sp = lambda x: f"{x:+.1f}"
for g in d["games"]:
    if isinstance(g["locksai_margin"], str):
        out.append(g); continue
    away, home = g["game"].split(" @ ")
    m = float(g["locksai_margin"])
    ms = g["market_spread"]; mt = g["market_total"]
    out.append({**g, "game": f"{away} at {home}",
                "locksai_margin": f"{home} {sp(-m)}",
                "locksai_total": f"{float(g['locksai_total']):.1f}",
                "locksai_win_prob_home": f"{min(98, max(2, round(float(g['locksai_win_prob_home'])*100)))}%",
                "market_spread": sp(float(ms)) if ms is not None else "",
                "market_total": f"{float(mt):.1f}" if mt is not None else ""})
d["games"] = out
json.dump(d, open(p, "w"), indent=2)
# Fill blank market_spread / market_total from odds_check.json in the same folder (sport + both teams, either
# away/home order). Never overwrites a market value that is already present.
try:
    import os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from pathlib import Path as _P
    from betting_model.market_join import fill_file as _fill
    _st = _fill(_P(p), _P(p).resolve().parent / "odds_check.json")
    if _st:
        print(f"market join {p}: filled spread {_st['filled_spread']}, total {_st['filled_total']}, "
              f"still blank {_st['still_blank']} of {_st['games']}")
except Exception as _e:
    print(f"market join skipped for {p}: {_e!r}", file=sys.stderr)
