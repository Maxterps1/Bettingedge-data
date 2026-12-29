#!/usr/bin/env python3
"""locksAI daily edge report for NBA, NHL and NCAA men's basketball.

  python run_daily.py --date 2026-12-03 [--sports nba,nhl,ncaab] [--lines-csv my_lines.csv] [--log-paper]

Writes reports/<date>/edges_<date>.md (readable report), flagged_<date>.csv, all_markets_<date>.csv,
projections_<date>.csv and site_crosscheck_<date>.md/.csv, then writes the JSON feed (picks.json, model.json,
games.json) into /workspace/bettingedge-data-repo/ (files only: no git commit or push). Nothing is ever bet.
"""
import argparse
import datetime as dt
import logging
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from betting_model.display_copy import injury_status
from betting_model import betlog
from betting_model.config import FOOTBALL, REPORTS, SPORTS
from betting_model.crosscheck import ratings_report
from betting_model.data import espn_bpi_home_win, injuries
from betting_model.edges import flag, market_rows, model_weight
from betting_model.fetch import FAILURES, SUCCESSES
import json
from betting_model.factors import team_factors
from betting_model.injuries import live_adjustments, load_injury_params
from betting_model.model import apply_inputs, components, finalize, load_adjustments, load_goalies, load_params
from betting_model.odds import no_vig
from betting_model.pipeline import load_sport, resolve_market
from betting_model.ratings import add_rest

TZ = ZoneInfo("America/Los_Angeles")
ap = argparse.ArgumentParser()
ap.add_argument("--date", default=dt.datetime.now(TZ).date().isoformat())
ap.add_argument("--sports", default="nba,nhl,ncaab,nfl,ncaaf")
ap.add_argument("--lines-csv", default=None, help="manual lines that override the feeds (see inputs/lines_template.csv)")
ap.add_argument("--log-paper", action="store_true", help="log flagged plays as paper bets for CLV tracking")
ap.add_argument("--no-site", action="store_true", help="skip the bettingedge.grok.me cross-check")
ap.add_argument("--no-feed", action="store_true", help="skip writing the JSON feed")
ap.add_argument("--feed-dir", default=None, help="feed output folder (default /workspace/bettingedge-data-repo)")
args = ap.parse_args()
if __name__ == "__main__":
    from betting_model import run_cache as _run_cache
    _run_cache.start()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
date = args.date
today = dt.date.fromisoformat(date)
outdir = REPORTS / date
outdir.mkdir(parents=True, exist_ok=True)
manual = pd.read_csv(args.lines_csv, comment="#") if args.lines_csv else None


def _nba_lineup_live() -> bool:
    """The NBA lineup-ratings trial (trial_model.py) replaces the NBA injury adjustment (no double count)."""
    try:
        from betting_model.trial_model import live_features
        return "nba_player_lineup" in live_features("nba")
    except Exception:
        return False


def fmt_odds(x):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.0f}"


def pt_time(s):
    return pd.Timestamp(s).tz_convert(TZ).strftime("%-I:%M %p")


def override_lines(p, sport):
    if manual is None:
        return p
    m = manual[manual.sport.str.lower() == sport]
    for _, r in m.iterrows():
        sel = (p.game_id.astype(str) == str(r.get("game_id"))) | ((p.home_abbr == r.get("home_abbr")) & (p.away_abbr == r.get("away_abbr")))
        for c in ("spread_home", "spread_odds_home", "spread_odds_away", "ml_home", "ml_away", "total", "over_odds", "under_odds"):
            if c in r and pd.notna(r[c]):
                p.loc[sel, f"dk_{c}"] = r[c]
        p.loc[sel, "an_books"] = 0  # manual numbers take precedence over the feeds
    return resolve_market(p)


all_markets, flagged_all, proj_all, sections, xsrc = [], [], [], [], []
injury_entries, injury_tilts = [], []
props_all, props_status = [], []
if __name__ == "__main__" and __import__("os").environ.get("LOCKSAI_WARM_KENPOM") == "1":
    # Warm runs share KenPom even when this day's slate has no college basketball games.
    try:
        from betting_model import kenpom as _warm_kp
        _warm_kp.load_ratings()
        _ws = _warm_kp.status()
        print("KenPom warm refresh:", {k: _ws.get(k) for k in ("state", "configured", "logged_in", "teams", "last_ok", "error")})
    except Exception as e:
        print(f"KenPom warm refresh skipped: {type(e).__name__}")

if __name__ == "__main__":
    try:
        from betting_model.preload import preload
        preload(args.sports.split(","), today, full=not args.no_feed)
    except Exception as e:
        print(f"parallel preload skipped: {e!r}")

for sport in args.sports.split(","):
    cfg = SPORTS[sport]
    prm = load_params(sport)
    games = load_sport(sport, today)
    if games.empty:
        sections.append(f"## {sport.upper()}\n\nNo data could be loaded; see the data-source log below.\n")
        continue
    games = add_rest(games)
    comp = components(sport, games, date, prm, rested=True)
    if comp.empty:
        sections.append(f"## {sport.upper()}\n\nNo games on {date}.\n")
        continue
    comp = apply_inputs(sport, comp, date)
    try:   # live trial features, old model kept as control (betting_model/trial_model.py, 2026-12-15)
        from betting_model.trial_model import attach as _trial_attach
        comp = _trial_attach(sport, games, comp, date)
    except Exception as e:
        print(f"trial features skipped for {sport}: {e!r}")
    goalie_info = {}
    inj_params = load_injury_params(sport)
    ga = None
    if sport == "nhl":
        from betting_model.goalies import goalie_adjustments
        ga = goalie_adjustments(comp, date)
        manual_g = load_goalies(date)
        manual_teams = set(manual_g.team.astype(str).str.lower()) if len(manual_g) else set()
        for _, r in ga.iterrows():
            i = comp.index[comp.game_id == r.game_id][0]
            row = comp.loc[i]
            delta = 0.0
            for side, sign in (("home", -1), ("away", 1)):
                if {str(row[f"{side}_abbr"]).lower(), str(row[f"{side}_name"]).lower()} & manual_teams:
                    continue  # manual goalie input wins
                delta += sign * float(r.get(f"{side}_ga_delta", 0) or 0)
            if inj_params.get("adopted"):
                delta = 0.0  # the adopted availability model includes the goalie adjustment (no double count)
            comp.at[i, "adj_home"] += delta
            if abs(delta) > 1e-9:
                comp.at[i, "adj_notes"] += f"goalie adj {delta:+.2f} goals (home view); "
            goalie_info[r.game_id] = (f"{r.away_goalie or '?'} ({r.away_goalie_status}) vs "
                                      f"{r.home_goalie or '?'} ({r.home_goalie_status})")
    # ---- football: adopted rest/travel/QB/weather factors + ESPN injury notes (betting_model/football.py)
    football_info = {}
    if sport in FOOTBALL:
        try:
            from betting_model.football import apply_live
            comp, f_entries, football_info = apply_live(sport, games, comp, date, prm)
            injury_entries.extend(f_entries)
        except Exception as e:
            print(f"football factors failed softly for {sport}: {e!r}")
    # ---- injury / availability model (manual inputs/*.csv rows override it team by team)
    try:
        if sport in FOOTBALL:
            raise LookupError("football availability is handled by betting_model.football")
        man = load_adjustments(sport, date)
        man_g = load_goalies(date) if sport == "nhl" else None
        inj_df, inj_notes = live_adjustments(
            sport, games, comp, date, prm, goalie_df=ga,
            skip_teams=set(man.team.astype(str).str.lower()) if len(man) else set(),
            skip_goalie_teams=set(man_g.team.astype(str).str.lower()) if man_g is not None and len(man_g) else set())
    except LookupError:
        inj_df, inj_notes = pd.DataFrame(columns=["game_id", "inj_adj_home", "inj_adj_home_unadopted"]), []
    except Exception as e:
        print(f"injury model failed softly for {sport}: {e!r}")
        inj_df, inj_notes = pd.DataFrame(columns=["game_id", "inj_adj_home", "inj_adj_home_unadopted"]), []
    notes_by_gid = {n["game_id"]: n["notes"] for n in inj_notes}
    if sport not in FOOTBALL and len(inj_df):   # display columns (Dec 14 2026): injury_adj / injury_notes
        comp["injury_adj"], comp["injury_notes"] = 0.0, ""
        comp["shadow_margin_adj"] = 0.0
        _adopted = bool(inj_params.get("adopted")) or sport == "nhl"
        _trial = bool(inj_params.get("trial")) and not inj_params.get("rolled_back")
        for _, r in inj_df.iterrows():
            idx = comp.index[comp.game_id == r.game_id]
            if not len(idx):
                continue
            comp.at[idx[0], "injury_adj"] = float(r.inj_adj_home if _adopted else r.inj_adj_home_unadopted)
            nts = notes_by_gid.get(r.game_id, [])
            txt = "; ".join(f"{n['team']}: {n['player']} ({injury_status(n)}, {n['impact']})" for n in nts[:4])
            _nba_rep = sport == "nba" and _nba_lineup_live()
            if _adopted and _trial and not _nba_rep:
                comp.at[idx[0], "shadow_margin_adj"] = -float(r.inj_adj_home)
                if _nba_rep:
                    txt = (f"injury adj {float(r.inj_adj_home):+.2f} not applied (replaced by the NBA lineup-ratings trial): " + txt) if txt else ""
                else:
                    txt = (f"{'injury/goalie' if sport == 'nhl' else 'injury'} adj {float(r.inj_adj_home):+.2f} (trial): " + txt) if txt else\
                 f"{'injury/goalie' if sport == 'nhl' else 'injury'} adj {float(r.inj_adj_home):+.2f} (trial)"
            comp.at[idx[0], "injury_notes"] = txt if _adopted else (("injury tilt not applied (not adopted): " + txt) if txt else "")
    for _, r in inj_df.iterrows():
        i = comp.index[comp.game_id == r.game_id][0]
        if abs(r.inj_adj_home) > 1e-9:
            comp.at[i, "adj_home"] += r.inj_adj_home
            comp.at[i, "adj_notes"] += f"injury model {r.inj_adj_home:+.2f} {'goals' if sport == 'nhl' else 'pts'} (home view); "
        row = comp.loc[i]
        nts = notes_by_gid.get(r.game_id, [])
        injury_entries.append({"sport": sport.upper(), "game": f"{row.away_name} at {row.home_name}", "notes": nts})
        injury_tilts.append({"sport": sport, "game_id": str(r.game_id), "home_name": row.home_name, "away_name": row.away_name,
                             "tilt_home": round(float(r.inj_adj_home_unadopted), 3), "adopted": bool(inj_params.get("adopted")),
                             "top_note": (f"{nts[0]['player']} ({nts[0]['status']}, {nts[0]['impact']})" if nts else ""),
                             "n_notes": len(nts), "has_report": bool(r.get("has_report")), "goalie_info": bool(r.get("goalie_info"))})
    if sport == "ncaab" and "btv_margin_shift" in getattr(locals().get("inj_df"), "columns", []):   # BartTorvik player injuries trial
        _bm = inj_df.assign(game_id=inj_df.game_id.astype(str)).drop_duplicates("game_id").set_index("game_id")
        _gk = comp.game_id.astype(str)
        for _c in ("btv_margin_shift", "btv_total_adj", "btv_total_trial", "btv_matched"):
            comp[_c] = _gk.map(_bm[_c]).fillna(0.0).astype(float).to_numpy()
    # ---- situational factors that passed the walk-forward test (factor_backtest.py -> calibration.json)
    fac = {k: v for k, v in (prm.get("factors") or {}).items() if v.get("adopted")}
    if fac and sport not in FOOTBALL:   # football factors were applied above
        tf = comp[["game_id"]].merge(team_factors(games), on="game_id", how="left").fillna(0)
        add = sum(float(v["coef"]) * tf[k].to_numpy(float) for k, v in fac.items())
        comp["adj_home"] = comp["adj_home"].to_numpy(float) + add
        for i, a_ in zip(comp.index, add):
            if abs(a_) >= 0.05:
                comp.at[i, "adj_notes"] += f"situational factors {a_:+.2f} (home view); "
    # ---- player projections (information only)
    try:
        if sport in FOOTBALL:
            raise LookupError("no football player projections (no free prop line history to test against)")
        from betting_model.props import build_props
        bt_file = REPORTS / f"props_backtest_{date}.json"
        bts = sorted(REPORTS.glob("props_backtest_*.json"))
        bt = json.loads((bt_file if bt_file.exists() else bts[-1]).read_text()).get(sport) if bts or bt_file.exists() else None
        pr, pr_status = build_props(sport, games, comp, date, inj_notes, bt)
        props_all.extend(pr)
        if pr_status:
            props_status.append(f"{sport.upper()} {pr_status}")
    except LookupError:
        pass
    except Exception as e:
        props_status.append(f"{sport.upper()} projections failed: {e!r}"[:200])
    p = finalize(sport, comp, prm)
    p = override_lines(p, sport)
    p["mkt_margin"] = -p["spread_home"]
    if sport != "nhl":
        from concurrent.futures import ThreadPoolExecutor as _BPIPool
        ids = list(p.game_id)
        if len(ids) > 1:
            with _BPIPool(max_workers=6) as pool:
                p["bpi_home_win"] = list(pool.map(lambda gid: espn_bpi_home_win(sport, gid), ids))
        else:
            p["bpi_home_win"] = [espn_bpi_home_win(sport, gid) for gid in ids]
    inj = injuries(sport)

    warn = {}
    for _, g in p.iterrows():
        w = []
        if min(g.gp_home, g.gp_away) < 8:
            w.append(f"early season ({int(min(g.gp_home, g.gp_away))} games)")
        if sport == "ncaab" and pd.isna(g.get("trank_margin_home")):
            w.append("no T-Rank match")
        if pd.notna(g.get("dk_spread_home")) and pd.notna(g.get("an_spread_home")) and abs(g.dk_spread_home - g.an_spread_home) > 1:
            w.append(f"ESPN-DK line {g.dk_spread_home:+g} differs from consensus {g.an_spread_home:+g}")
        if pd.notna(g.get("an_spread_range")) and g.an_spread_range >= 1.5:
            w.append(f"books split on spread (range {g.an_spread_range:g})")
        for side in ("home_name", "away_name"):
            outs = [x for x in inj.get(g[side], []) if any(k in x for k in ("(Out)", "Doubtful", "Injured Reserve"))]
            q = [x for x in inj.get(g[side], []) if any(k in x for k in ("Questionable", "Day-To-Day"))]
            if q:
                w.append(f"{g[side].split()[-1]} questionable: {', '.join(x.split(' (')[0] for x in q[:3])}")
        if sport == "nhl" and goalie_info.get(g.game_id, "").count("Confirmed") < 2:
            w.append("goalies not both confirmed")
        if g.adj_notes:
            w.append(g.adj_notes.strip().rstrip(";"))
        if football_info.get(g.game_id):
            w.append(football_info[g.game_id])
        warn[g.game_id] = "; ".join(w)

    rows = []
    for _, g in p.iterrows():
        for r in market_rows(sport, g, prm):
            r["warnings"] = warn[g.game_id]
            # cross-source check for sides: do the external ratings agree with our model against the market?
            ext = []
            if r["market"] in ("spread", "moneyline") and sport == "ncaab" and pd.notna(g.get("trank_margin_home")):
                t_edge = g.trank_margin_home - g.mkt_margin
                side_home = r["side"] == g.home_name
                ext.append("T-Rank agrees" if (t_edge > 0) == side_home else "T-Rank sides with market")
            if r["market"] in ("spread", "moneyline") and pd.notna(g.get("bpi_home_win")) and pd.notna(g.get("p_ml_home_mkt")):
                b_edge = g.bpi_home_win - g.p_ml_home_mkt
                side_home = r["side"] == g.home_name
                lab = "ESPN FPI" if sport in FOOTBALL else "ESPN BPI"
                ext.append(f"{lab} agrees" if (b_edge > 0) == side_home else f"{lab} sides with market")
            r["external_check"] = "; ".join(ext)
            if ext and all("sides with market" in e for e in ext):
                r["warnings"] = (r["warnings"] + "; " if r["warnings"] else "") + "external models side with market"
            rows.append(r)
    mk = flag(pd.DataFrame(rows), sport)
    all_markets.append(mk)
    fl = mk[mk.flagged].sort_values("ev_best", ascending=False)
    flagged_all.append(fl)

    keep = ["sport", "game_id", "start_utc", "away_name", "home_name", "away_abbr", "home_abbr", "proj_away", "proj_home", "proj_margin",
            "proj_total", "p_home_win", "spread_home", "total", "p_ml_home_mkt", "market_source", "gp_home", "gp_away",
            "ridge_home", "ridge_away"]
    keep += [c for c in ("xg_home", "xg_away", "trank_margin_home", "bpi_home_win", "adj_home",
                         "injury_adj", "injury_notes", "weather_adj", "weather_note", "shadow_margin_adj") if c in p]
    pc = p[keep].copy()
    pc["warnings"] = pc.game_id.map(warn)
    if goalie_info:
        pc["goalies"] = pc.game_id.map(goalie_info)
    proj_all.append(pc)
    xsrc.append((sport, ratings_report(p)))

    # ---------------- markdown for this sport
    unit = "goals" if sport == "nhl" else "pts"
    s = [f"## {sport.upper()}: {len(p)} games", ""]
    s.append(f"Model weight vs market: spread/puck line {model_weight(sport, 'spread', prm):.2f}, moneyline "
             f"{model_weight(sport, 'moneyline', prm):.2f}, total {model_weight(sport, 'total', prm):.2f} "
             f"(backtest-fitted, floored at {cfg.extra.get('min_model_weight', 0.1)}).")
    s.append("")
    s.append(f"| Game (PT) | Market | Model margin (home, {unit}) | Market spread (home) | Model total | Market total | "
             "Model home win | Market home win (no-vig) | Other systems | Notes |")
    s.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, g in p.sort_values("start_utc").iterrows():
        other = []
        if pd.notna(g.get("trank_margin_home")):
            other.append(f"T-Rank {g.trank_margin_home:+.1f}")
        if pd.notna(g.get("bpi_home_win")):
            other.append(f"{'FPI' if sport in FOOTBALL else 'BPI'} {100 * g.bpi_home_win:.0f}%")
        if sport == "nhl" and pd.notna(g.get("xg_home")):
            other.append(f"xG-only {g.xg_home - g.xg_away:+.2f}")
        if g.game_id in goalie_info:
            other.append(goalie_info[g.game_id])
        sp = "" if pd.isna(g.spread_home) else f"{g.spread_home:+g}"
        tt = "" if pd.isna(g.total) else f"{g.total:g}"
        mw = "" if pd.isna(g.get("p_ml_home_mkt")) else f"{100 * g.p_ml_home_mkt:.0f}%"
        src = "consensus" if str(g.market_source).startswith("consensus") else g.market_source
        s.append(f"| {g.away_name} @ {g.home_name} ({pt_time(g.start_utc)}) | {src} | {g.proj_margin:+.1f} | {sp} | "
                 f"{g.proj_total:.1f} | {tt} | {100 * g.p_home_win:.0f}% | {mw} | {'; '.join(other)} | {warn[g.game_id]} |")
    s.append("")
    sections.append("\n".join(s))
    if args.log_paper and not fl.empty:
        for _, r in fl.iterrows():
            betlog.add_bet(date, sport, r.game_id, r.matchup, r.market, r.side, r.line_value, r.price,
                           stake=max(float(r.stake_pct_bankroll), 0.0), kind="paper", model_p=r.p_blended,
                           model_ev=r.ev_best, note=f"{r.confidence}; {r.book}")

allm = pd.concat(all_markets, ignore_index=True) if all_markets else pd.DataFrame()
flg = pd.concat(flagged_all, ignore_index=True) if flagged_all else pd.DataFrame()
proj = pd.concat(proj_all, ignore_index=True) if proj_all else pd.DataFrame()
allm.to_csv(outdir / f"all_markets_{date}.csv", index=False)
flg.to_csv(outdir / f"flagged_{date}.csv", index=False)
proj.to_csv(outdir / f"projections_{date}.csv", index=False)
try:  # trial shadow control log (trial_guard.py)
    import trial_guard
    trial_guard.log_shadow([proj])
except Exception as e:
    print(f"trial shadow log skipped: {e!r}")

gen = dt.datetime.now(TZ).strftime("%Y-%m-%d %-I:%M %p PT")
L = [f"# locksAI edge report: {date}", "",
     f"Generated {gen}. Market = median of up to 7 sportsbooks (Action Network feed), else ESPN's DraftKings line. "
     "Lines move: recheck before acting.", "",
     "> **Read this first.** In backtests the closing market beat locksAI in every sport, so the model is shrunk "
     "hard toward the market and flags are rare and small. Nothing here is a lock or a guaranteed edge, and the "
     "stake column is a mechanical quarter-Kelly suggestion capped at 2% of bankroll, not advice. Validate with "
     "paper bets and closing-line value (`python bets.py report`) before risking money.", ""]
L += ["## Flagged plays (all sports)", ""]
if flg.empty:
    L += ["None cleared the minimum-edge rules today. That is the expected result most days in efficient markets.", ""]
else:
    L += ["| Sport | Game | Bet | Best price (book) | Median price | Model raw | Market fair | Blended | EV at best | "
          "Stake % | Model vs market | Confidence | External check | Warnings |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in flg.sort_values("ev_best", ascending=False).iterrows():
        line = "" if r.line == "ML" else f" {r.line}"
        mm = "" if pd.isna(r.model_minus_market) else f"{r.model_minus_market:+.1f}"
        L.append(f"| {r.sport.upper()} | {r.matchup} | {r.side}{line} ({r.market}) | {fmt_odds(r.price)} ({r.book}) | "
                 f"{fmt_odds(r.price_median)} | {100 * r.p_model_raw:.1f}% | {100 * r.p_market_fair:.1f}% | "
                 f"{100 * r.p_blended:.1f}% | {100 * r.ev_best:+.1f}% | {r.stake_pct_bankroll:.2f} | {mm} | {r.confidence} | "
                 f"{r.get('external_check', '')} | {r.warnings} |")
    L.append("")
# biggest disagreements (informational, not flagged)
if not allm.empty:
    sides = allm[allm.market.isin(["spread", "total"]) & allm.model_minus_market.notna()]
    top = sides.sort_values("model_minus_market", ascending=False).head(8)
    L += ["## Biggest model-vs-market disagreements (informational, not recommendations)", "",
          "The backtest shows raw disagreements like these are mostly the market knowing something the model does not "
          "(injuries, lineup news). They are listed so you can check the news, not to bet blindly.", "",
          "| Sport | Game | Side | Line | Model minus market | Raw model prob | Market fair | Flagged |", "|---|---|---|---|---|---|---|---|"]
    for _, r in top.iterrows():
        L.append(f"| {r.sport.upper()} | {r.matchup} | {r.side} | {r.line} | {r.model_minus_market:+.1f} | "
                 f"{100 * r.p_model_raw:.0f}% | {100 * r.p_market_fair:.0f}% | {'yes' if r.flagged else 'no'} |")
    L.append("")
L += sections
L += ["## Cross-source checks for today", ""]
for sport, rep in xsrc:
    if rep.get("correlations") and rep.get("games", 0) >= 5:
        L.append(f"- {sport.upper()} ({rep.get('games', '?')} games): " + ", ".join(f"{k} {v}" for k, v in rep.items() if k != "correlations")
                 + f"; correlation of model margin with market margin: {rep['correlations'].get('model', {}).get('market', 'n/a')}")
# ---------------- site vs locksAI (read-only, fails soft)
if not args.no_site and not proj.empty:
    from betting_model.site import compare, fetch_site, markdown_section
    try:
        site_df, site_status = fetch_site(proj)
        site_cmp = compare(proj, site_df)
    except Exception as e:  # never let the site break the report
        site_cmp, site_status = pd.DataFrame(), f"cross-check failed softly: {e!r}"
    site_md = markdown_section(site_cmp, site_status)
    (outdir / f"site_crosscheck_{date}.md").write_text("\n".join(site_md) + "\n")
    site_cmp.to_csv(outdir / f"site_crosscheck_{date}.csv", index=False)
    L += [""] + site_md
L += ["", "## Data sources this run", ""]
for k, v in sorted(SUCCESSES.items()):
    L.append(f"- OK: {k} ({v} fresh fetches; the rest from cache)")
seen = set()
for f in FAILURES:
    key = (f["source"], str(f["error"])[:60])
    if key not in seen:
        seen.add(key)
        L.append(f"- FAILED: {f['source']}: {f['error']} ({f['url']})")
if not FAILURES:
    L.append("- No fetch failures.")
(outdir / f"edges_{date}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# ---------------- JSON feed for bettingedge.grok.me (writes files only; never git)
import json as _json
(outdir / f"injuries_{date}.json").write_text(_json.dumps(injury_tilts, indent=1))
if not args.no_feed:
    import subprocess
    import sys
    from pathlib import Path
    from betting_model.feed import DEFAULT_DIR, export, write_extra
    from betting_model.results_feed import build_injuries, build_props_doc
    feed_dir = Path(args.feed_dir) if args.feed_dir else DEFAULT_DIR
    try:
        # picks.json is owned by the 10 AM routine: run_daily never writes it
        try:  # season / last-7 record from the tracking DB: the same plays results.json counts
            from betting_model import tracking
            rec = tracking.model_record(today)
        except Exception as e:
            print(f"model record from tracking failed ({e!r}); falling back to paper bets")
            rec = betlog.record("paper", date)
        paths = export(date, REPORTS, rec, feed_dir, include_picks=False)
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "stringify_games.py"), str(paths["games"])], check=True)
        try:  # keep lines a source outage would blank out (results_feed.carry_prop_lines)
            from betting_model.results_feed import carry_prop_lines
            _pp = feed_dir / "player_props.json"
            props_all, _n = carry_prop_lines(props_all, _json.loads(_pp.read_text()) if _pp.exists() else None)
            if _n:
                props_status.append(f"{_n} prop lines carried from the last update (sources returned none this run)")
        except Exception as e:
            print(f"prop line carry-over skipped: {e!r}")
        paths.update(write_extra(feed_dir, {"injuries": build_injuries(injury_entries),
                                            "player_props": build_props_doc(props_all)}))
        if props_status:
            print("player props: " + "; ".join(props_status))
        print("\nfeed written (not committed): " + ", ".join(str(p) for p in paths.values()))
    except Exception as e:
        print(f"\nfeed NOT written: {e!r}")
    try:  # ufc.json: UFC Elo model + market odds, paper-logs its picks (fails softly)
        from betting_model import ufc
        up, us = ufc.export(feed_dir, dt.date.fromisoformat(date))
        print(f"ufc feed written (not committed): {up} {us}")
    except Exception as e:
        print(f"ufc.json NOT written: {e!r}")
    # moves.json, public.json (monitor) then results.json + health.json (settlement); each fails softly
    here = str(Path(__file__).resolve().parent)
    for cmd in (["monitor.py", "--out", str(feed_dir)], ["results.py", "settle", "--date", date, "--out", str(feed_dir)]):
        r = subprocess.run([sys.executable, *cmd], cwd=here, capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-1500:])
    try:  # settlement may have changed the record; keep started games out of games.json / football_week.json / flags
        from betting_model import tracking
        from betting_model.feed import finalize_feeds, sync_model_record
        print("model record synced:", sync_model_record(feed_dir, tracking.model_record(today)),
              "| pruned:", finalize_feeds(feed_dir))
        from betting_model.market_join import orient_to_board
        print("oriented to board:", orient_to_board(feed_dir))
        from betting_model.feed import refresh_edge_and_leans   # after orient: odds_check now matches games.json names
        print("edge rank + totals leans:", refresh_edge_and_leans(feed_dir))
    except Exception as e:
        print(f"post-run feed fixes failed: {e!r}")
    # games.json / model.json written above come from this run's single-date CSVs (projections_<date>.csv), so they hold
    # only today's games. The site board is the Pacific today+tomorrow slate (same window as the GitHub Actions
    # backup): rebuild it with export_slate_games.py, which keeps today's published projections and adds tomorrow.
    # 2026-12-08 10:26 AM PT: a box run_daily without this step left games.json with 55 games (today only) while the
    # backup had 96 (today + 41 tomorrow).
    r = subprocess.run([sys.executable, "export_slate_games.py", "--date", date, "--out", str(feed_dir)],
                       cwd=here, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-1500:])
    if r.returncode != 0:
        print(f"slate export (today+tomorrow) failed: exit {r.returncode}; box_push guard restores missing days")

# Website Top 10: publish the full gated model ranking after the final today+tomorrow slate is built.
if not args.no_feed:
    try:
        from pathlib import Path as _Top10Path
        from betting_model.feed import DEFAULT_DIR as _TOP10_DEFAULT
        from betting_model.top10 import refresh as _refresh_top10
        print("Top 10:", _refresh_top10(_Top10Path(args.feed_dir) if args.feed_dir else _TOP10_DEFAULT))
    except Exception as e:
        print(f"Top 10 refresh failed: {e!r}")

if __name__ == "__main__":
    print("Shared history cache:", _run_cache.summary())
