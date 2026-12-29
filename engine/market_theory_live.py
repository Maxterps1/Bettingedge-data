#!/usr/bin/env python3
"""Part 2 of the market-theory study: things only our 12-day line-snapshot history and graded plays can answer.

  python market_theory_live.py [--frames DIR] [--out DIR]

  timing   how much of a game's eventual line move is still to come N hours before the game (history/lines.sqlite)
  splits   public-bet / money splits vs results (small: only games that finished since Dec 3)
  plays    our graded plays by how many hours before the game we flagged them (CLV, units)
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FRAMES = Path("/workspace/market-theory-1215")
LINES_DB = Path("/workspace/betting-model/history/lines.sqlite")
TRACK_DB = Path("/workspace/betting-model/history/tracking.sqlite")
HOURS = (72, 48, 24, 12, 6, 3, 1)


def ts(s):
    return pd.to_datetime(s, utc=True, format="ISO8601")


def timing(cons: pd.DataFrame) -> list[dict]:
    out = []
    cons = cons.copy()
    cons["t"] = ts(cons.ts); cons["start"] = ts(cons.start_utc)
    cons["h"] = (cons.start - cons.t).dt.total_seconds() / 3600
    cons = cons[(cons.h > 0.25)]
    for sp, d in cons.groupby("sport"):
        if sp == "ufc":
            continue
        for mk, col in (("spread", "spread_home"), ("total", "total"), ("moneyline", "p_home")):
            rows = {h: [] for h in HOURS}
            cont = {h: [] for h in HOURS}
            for aid, gdf in d.groupby("an_id"):
                gdf = gdf.dropna(subset=[col]).sort_values("t")
                if len(gdf) < 6:
                    continue
                sc = 100.0 if col == "p_home" else 1.0       # moneyline: win-chance points
                final = float(gdf.iloc[-1][col]) * sc; first = float(gdf.iloc[0][col]) * sc
                fh = float(gdf.iloc[-1]["h"])
                for h in HOURS:
                    sub = gdf[gdf.h >= h]
                    if len(sub) == 0 or fh > h:       # need the final snapshot to be later than the cut
                        continue
                    lh = float(sub.iloc[-1][col]) * sc
                    rows[h].append(abs(final - lh))
                    pre = lh - first
                    if abs(pre) > 0.01 and abs(final - lh) > 0.01:
                        cont[h].append(1.0 if (final - lh) * pre > 0 else 0.0)
            for h in HOURS:
                if len(rows[h]) >= 15:
                    out.append({"sport": sp.upper(), "market": mk, "hours_before": h, "games": len(rows[h]),
                                "avg_move_still_to_come": round(float(np.mean(rows[h])), 2),
                                "pct_games_that_still_move": round(100 * float(np.mean(np.array(rows[h]) > 0.01)), 0),
                                "continues_earlier_direction_pct": round(100 * float(np.mean(cont[h])), 0) if len(cont[h]) >= 10 else None,
                                "n_dir": len(cont[h])})
    return out


def graded_pairs(cons: pd.DataFrame) -> pd.DataFrame:
    last = cons.sort_values("ts").groupby(["sport", "an_id"]).tail(1).copy()
    rows = []
    for sp in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
        g = pd.read_pickle(FRAMES / f"g_{sp}.pkl")
        g = g[g.season == "2026-27"].copy()
        g["k"] = g.home_name + "|" + g.away_name + "|" + g.start_utc.str[:10]
        l = last[last.sport == sp].copy()
        l["k"] = l.home + "|" + l.away + "|" + l.start_utc.str[:10]
        m = l.merge(g[["k", "home_score", "away_score", "completed"]], on="k", how="inner")
        m = m[m.completed.fillna(False) & m.home_score.notna()]
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def wl(res, price=-110):
    u = [(100 / -price if r == "W" else -1.0 if r == "L" else 0.0) for r in res]
    return {"n": len(res), "w": sum(r == "W" for r in res), "l": sum(r == "L" for r in res), "units": round(sum(u), 2),
            "roi": round(100 * sum(u) / max(1, len(u)), 1)}


def splits(cons: pd.DataFrame) -> list[dict]:
    m = graded_pairs(cons)
    out = []
    if m.empty:
        return out
    m["margin"] = m.home_score - m.away_score
    sp = m[(m.spread_tickets_home > 0) & m.spread_home.notna()].copy()
    cov = sp.margin + sp.spread_home
    sp["home_cov"] = np.where(cov > 0, "W", np.where(cov < 0, "L", "P"))
    flip = {"W": "L", "L": "W", "P": "P"}

    def block(key, label, theory, d, side_home):
        # side_home: boolean Series -> we bet home (True) or away (False)
        res = [(r if h else flip[r]) for r, h in zip(d.home_cov, side_home)]
        per = {s: wl([x for x, ss in zip(res, d.sport) if ss == s]) for s in sorted(d.sport.unique())}
        out.append({"key": key, "label": label, "theory": theory, "combined": wl(res), "by_sport": per})

    pub = sp[(sp.spread_tickets_home >= 65) | (sp.spread_tickets_home <= 35)]
    block("split_fade_public", "Fade the side with 65%+ of bets (spread)", "books shade toward the public side, so the other side is a little better",
          pub, pub.spread_tickets_home < 50)
    diverge = sp[(sp.spread_money_home - sp.spread_tickets_home).abs() >= 10]
    block("split_follow_money", "Back the side where money % beats bets % by 10+ points (spread)", "big bettors put more per ticket and are sharper",
          diverge, diverge.spread_money_home > diverge.spread_tickets_home)
    block("split_fade_money", "Fade the side where money % beats bets % by 10+ points (spread)", "(control) the other side of the same signal",
          diverge, diverge.spread_money_home < diverge.spread_tickets_home)
    tt = m[(m.total_over_tickets > 0) & m.total.notna()].copy()
    act = tt.home_score + tt.away_score
    tt["ou"] = np.where(act > tt.total, "O", np.where(act < tt.total, "U", "P"))
    hi = tt[tt.total_over_tickets >= 65]
    res = ["W" if o == "U" else "L" if o == "O" else "P" for o in hi.ou]
    out.append({"key": "split_under_public_over", "label": "Under when 65%+ of bets are on the Over",
                "theory": "the public loves overs", "combined": wl(res),
                "by_sport": {s: wl([r for r, ss in zip(res, hi.sport) if ss == s]) for s in sorted(hi.sport.unique())}})
    out.append({"key": "_sample", "label": "games with splits and a final score", "combined": {"n": len(m)},
                "by_sport": {s: {"n": int((m.sport == s).sum())} for s in sorted(m.sport.unique())}})
    return out


def _split_clv(d):
    from betting_model.tracking import clv_breakdown
    return clv_breakdown(d)


def _split_clv_average(d):
    from betting_model.tracking import clv_breakdown
    b = clv_breakdown(d)
    if len(b) == 1:
        return round(float(next(iter(b.values()))["average"]), 3)
    return None


def plays(cons: pd.DataFrame) -> list[dict]:
    t = sqlite3.connect(TRACK_DB)
    df = pd.read_sql("select * from tracked where result in ('W','L','P')", t)
    st = cons.sort_values("ts").groupby(["sport", "an_id"]).tail(1)[["sport", "an_id", "start_utc"]]
    df = df.merge(st, on=["sport", "an_id"], how="left")
    df["h"] = (ts(df.start_utc) - ts(df.detected_at)).dt.total_seconds() / 3600
    df = df[df.h.notna() & (df.h > -1)]
    df["bucket"] = pd.cut(df.h, [-2, 3, 6, 12, 24, 10000], labels=["under 3h", "3-6h", "6-12h", "12-24h", "24h+"])
    out = []
    for (src, b), d in df.groupby(["source", "bucket"], observed=True):
        clv = d.clv.dropna()
        out.append({"source": src, "hours_before_tip": str(b), "n": len(d), "w": int((d.result == "W").sum()), "l": int((d.result == "L").sum()),
                    "units": round(float(d.units.sum()), 2), "roi": round(100 * float(d.units.sum()) / len(d), 1),
                    "clv_avg": _split_clv_average(d), "clv_by_market": _split_clv(d),
                    "clv_pos_pct": round(100 * float((clv > 0).mean()), 0) if len(clv) else None, "n_clv": len(clv)})
    for (sp_, b), d in df.groupby(["sport", "bucket"], observed=True):
        clv = d.clv.dropna()
        out.append({"source": "all", "sport": sp_.upper(), "hours_before_tip": str(b), "n": len(d), "w": int((d.result == "W").sum()), "l": int((d.result == "L").sum()),
                    "units": round(float(d.units.sum()), 2), "roi": round(100 * float(d.units.sum()) / len(d), 1),
                    "clv_avg": _split_clv_average(d), "clv_by_market": _split_clv(d),
                    "clv_pos_pct": round(100 * float((clv > 0).mean()), 0) if len(clv) else None, "n_clv": len(clv)})
    # by tag (public side, sharp money, reverse line move) on the graded move plays
    tg = pd.read_sql("select * from tracked where result in ('W','L','P') and source='big_move'", t)
    rows = []
    for _, r in tg.iterrows():
        try:
            tags = json.loads(r.tags).get("tags", [])
        except Exception:
            tags = []
        rows.append(tags or ["none"])
    tg["tg"] = rows
    tag_out = []
    for tag in ("public_side", "sharp_money", "reverse_line_move", "none"):
        d = tg[tg.tg.map(lambda x: tag in x)]
        for sp_ in ["ALL"] + sorted(d.sport.unique()):
            x = d if sp_ == "ALL" else d[d.sport == sp_]
            if len(x):
                tag_out.append({"tag": tag, "sport": sp_.upper(), "n": len(x), "w": int((x.result == "W").sum()), "l": int((x.result == "L").sum()),
                                "units": round(float(x.units.sum()), 2), "roi": round(100 * float(x.units.sum()) / len(x), 1)})
    return out + [{"_tags": tag_out}]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "reports"))
    a = ap.parse_args(argv)
    c = sqlite3.connect(LINES_DB)
    cons = pd.read_sql("select * from cons", c)
    res = {"timing": timing(cons), "splits": splits(cons), "plays_by_hours": plays(cons)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "market_theory_live.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = main(["--out", "/workspace/market-theory-1215/out"] if len(sys.argv) == 1 else None)
    for k in ("timing", "splits", "plays_by_hours"):
        print("==", k)
        for x in r[k]:
            print(x)
