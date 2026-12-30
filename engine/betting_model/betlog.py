"""Bet log (SQLite) with closing-line-value (CLV) and ROI tracking."""
from __future__ import annotations

import datetime as dt
import sqlite3
from zoneinfo import ZoneInfo

import pandas as pd

from .config import ROOT
from .model import load_params
from .odds import american_to_decimal, implied_prob
from .probability import normal_cover, normal_over
from statistics import NormalDist

DB = ROOT / "bets" / "bets.sqlite"
REAL_DB = ROOT / "user_bets" / "real_bets.sqlite"   # private user bets: never synced to the public data repo
COLS = ["id", "placed_at", "date", "sport", "game_id", "matchup", "market", "side", "line", "price", "stake",
        "kind", "model_p", "model_ev", "close_line", "close_price", "close_opp_price", "close_fair_p",
        "clv_pct", "result", "profit", "note"]


def connect(kind: str = "paper"):
    path = REAL_DB if kind == "real" else DB
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS bets (id INTEGER PRIMARY KEY AUTOINCREMENT, placed_at TEXT,
        date TEXT, sport TEXT, game_id TEXT, matchup TEXT, market TEXT, side TEXT, line REAL, price REAL,
        stake REAL, kind TEXT, model_p REAL, model_ev REAL, close_line REAL, close_price REAL,
        close_opp_price REAL, close_fair_p REAL, clv_pct REAL, result TEXT, profit REAL, note TEXT)""")
    return con


def add_bet(date, sport, game_id, matchup, market, side, line, price, stake=1.0, kind="real",
            model_p=None, model_ev=None, note="") -> int:
    con = connect(kind)
    # avoid duplicate paper entries for the same pick
    if kind == "paper":
        dup = con.execute("SELECT id FROM bets WHERE kind='paper' AND game_id=? AND market=? AND side=? AND line IS ?",
                          (str(game_id), market, side, line)).fetchone()
        if dup:
            return dup[0]
    cur = con.execute("""INSERT INTO bets (placed_at,date,sport,game_id,matchup,market,side,line,price,stake,kind,
        model_p,model_ev,note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (dt.datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds"), date, sport, str(game_id), matchup, market,
                       side, line, price, stake, kind, model_p, model_ev, note))
    con.commit()
    return cur.lastrowid


def _side_is_home(b, g) -> bool:
    return b["side"] in (g["home_name"], g["home"], g["home_abbr"])


def _translate(p_fair_at_close: float, close_line: float, taken_line: float, sigma: float, kind: str) -> float:
    """Move a fair probability from the closing line to the line actually taken, assuming a Normal outcome
    centred where the closing market implies (mean = threshold + sigma * z(p))."""
    nd = NormalDist()
    p = min(max(p_fair_at_close, 1e-4), 1 - 1e-4)
    if kind == "spread":   # side covers if margin > -line
        mean = -close_line + sigma * nd.inv_cdf(p)
        w, push = normal_cover(mean, taken_line, sigma)
    else:                  # over wins if total > line; for unders pass mirrored numbers
        mean = close_line + sigma * nd.inv_cdf(p)
        w, push = normal_over(mean, taken_line, sigma)
    return w / (1 - push) if push < 1 else w


def closing_fair_prob(b: pd.Series, g: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Fair (no-vig, multi-book median when available) closing probability that the bet as taken wins,
    ignoring pushes. Returns (close_line, close_price_same_side_median, fair_p)."""
    prm = load_params(b["sport"])
    home = _side_is_home(b, g)
    if b["market"] == "moneyline":
        p = g.get("p_ml_home_mkt")
        if pd.isna(p):
            return None, None, None
        return None, (g.get("ml_home") if home else g.get("ml_away")), (p if home else 1 - p)
    if b["market"] in ("spread", "puck line"):
        sh, p = g.get("spread_home"), g.get("p_spread_home_mkt")
        if pd.isna(sh) or pd.isna(p):
            return None, None, None
        cl, ps = (sh, p) if home else (-sh, 1 - p)
        price = g.get("spread_odds_home") if home else g.get("spread_odds_away")
        if abs(cl - b["line"]) < 1e-9:
            return cl, price, ps
        if b["sport"] == "nhl":
            return cl, price, None  # puck lines are always +/-1.5; a different line cannot be compared
        return cl, price, _translate(ps, cl, b["line"], prm["margin_sigma"], "spread")
    if b["market"] == "total":
        t, p = g.get("total"), g.get("p_over_mkt")
        if pd.isna(t) or pd.isna(p):
            return None, None, None
        over = str(b["side"]).lower().startswith("o")
        price = g.get("over_odds") if over else g.get("under_odds")
        if abs(t - b["line"]) < 1e-9:
            return t, price, (p if over else 1 - p)
        if b["sport"] == "nhl":
            return t, price, None
        po = _translate(p, t, b["line"], prm["total_sigma"], "total")
        return t, price, (po if over else 1 - po)
    return None, None, None


def settle_bet(b: pd.Series, g: pd.Series) -> tuple[str, float] | None:
    if not g.get("completed") or pd.isna(g.get("home_score")):
        return None
    hs, as_ = g["home_score"], g["away_score"]
    home = _side_is_home(b, g)
    m = (hs - as_) if home else (as_ - hs)
    if b["market"] == "moneyline":
        v = m
    elif b["market"] in ("spread", "puck line"):
        v = m + b["line"]
    else:
        t = hs + as_
        v = (t - b["line"]) if str(b["side"]).lower().startswith("o") else (b["line"] - t)
    if abs(v) < 1e-9:
        return "push", 0.0
    dec = american_to_decimal(b["price"])
    return ("win", b["stake"] * (dec - 1)) if v > 0 else ("loss", -b["stake"])


def update(games_by_sport: dict[str, pd.DataFrame], kind: str | None = None) -> int:
    """Fill closing lines (for started/finished games) and results across paper and private real bets."""
    kinds = (kind,) if kind else ("paper", "real")
    total_n = 0
    for _k in kinds:
        total_n += _update_one(games_by_sport, _k)
    return total_n


def _update_one(games_by_sport: dict[str, pd.DataFrame], kind: str) -> int:
    con = connect(kind)
    bets = pd.read_sql("SELECT * FROM bets", con)
    n = 0
    for _, b in bets.iterrows():
        gdf = games_by_sport.get(b["sport"])
        if gdf is None or gdf.empty:
            continue
        g = gdf[gdf.game_id.astype(str) == str(b["game_id"])]
        if g.empty:
            continue
        g = g.iloc[0]
        started = pd.Timestamp(g["start_utc"]) <= pd.Timestamp.now(tz="UTC")
        sets = {}
        if started:
            cl, cp, fair = closing_fair_prob(b, g)
            sets.update(close_line=cl, close_price=cp)
            if fair is not None and not pd.isna(fair):
                be = implied_prob(b["price"])
                sets.update(close_fair_p=round(float(fair), 4), clv_pct=round(100 * (float(fair) / be - 1), 2))
        s = settle_bet(b, g)
        if s:
            sets.update(result=s[0], profit=round(s[1], 3))
        if sets:
            q = ", ".join(f"{k}=?" for k in sets)
            con.execute(f"UPDATE bets SET {q} WHERE id=?", (*sets.values(), int(b["id"])))
            n += 1
    con.commit()
    return n


def report(kind: str | None = None) -> str:
    frames = []
    for k in ((kind,) if kind else ("real", "paper")):
        try:
            con = connect(k)
            d = pd.read_sql("SELECT * FROM bets", con)
            con.close()
            if not d.empty:
                frames.append(d[d.kind == k] if "kind" in d.columns else d)
        except Exception:
            pass
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        return "No bets logged yet."
    lines = ["# Bet log report", ""]
    for k, grp in df.groupby("kind"):
        settled = grp[grp.result.notna()]
        clv = grp[grp.clv_pct.notna()]
        lines.append(f"## {k} bets: {len(grp)} logged, {len(settled)} settled")
        if len(settled):
            staked = settled.stake.sum()
            lines.append(f"- Record: {(settled.result == 'win').sum()}-{(settled.result == 'loss').sum()}-"
                         f"{(settled.result == 'push').sum()} | profit {settled.profit.sum():+.2f}u on {staked:.2f}u staked "
                         f"| ROI {100 * settled.profit.sum() / staked:+.1f}%")
        if len(clv):
            beat = (clv.clv_pct > 0).mean()
            lines.append(f"- CLV: average {clv.clv_pct.mean():+.2f}% | got a better number than the close on {100 * beat:.0f}% of {len(clv)} bets")
            lines.append("  (Positive average CLV over a few hundred bets is the best early evidence of a real edge; ROI over "
                         "small samples is mostly noise.)")
        g2 = grp.assign(month=grp.date.str[:7]).groupby(["month", "sport"]).agg(
            bets=("id", "size"), profit=("profit", "sum"), staked=("stake", "sum"), avg_clv=("clv_pct", "mean"))
        lines.append("")
        lines.append(g2.round(2).to_markdown())
        lines.append("")
    return "\n".join(lines)


def record(kind: str = "paper", asof: str | None = None) -> dict:
    """Settled win-loss-push record, overall and for the 7 days ending `asof` (YYYY-MM-DD, inclusive)."""
    con = connect(kind)
    df = pd.read_sql("SELECT date, result, kind FROM bets", con)
    df = df[(df.kind == kind) & df.result.notna()]
    asof_d = dt.date.fromisoformat(asof) if asof else dt.datetime.now(ZoneInfo("America/Los_Angeles")).date()
    df = df[pd.to_datetime(df.date).dt.date <= asof_d]
    last = df[pd.to_datetime(df.date).dt.date > asof_d - dt.timedelta(days=7)]

    def wlp(d):
        return {"wins": int((d.result == "win").sum()), "losses": int((d.result == "loss").sum()),
                "pushes": int((d.result == "push").sum())}
    return {**wlp(df), "last7": wlp(last)}
