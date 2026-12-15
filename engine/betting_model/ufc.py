"""UFC fight model: Elo-style fighter ratings from every ESPN-listed UFC / Contender Series result since 2008,
moneyline win probabilities, a goes-the-distance / rounds model, multi-book odds from Action Network
(Caesars, FanDuel, DraftKings, BetMGM, bet365, BetRivers, Unibet; open = book 30), no-vig probabilities,
edge vs market, paper-pick tracking and the ufc.json feed.

Sources (public, no login): ESPN site API mma/ufc scoreboard (cards, results, rounds, judges' cards);
Action Network ufc scoreboard (odds by US-Eastern date; prices for past dates are closing prices; method).
Odds history on Action Network only reaches back to about December 2025, so the market comparison uses 2026.

Rating (fit_elo):
  p(A beats B) = 1 / (1 + 10 ** (-(R_A - R_B) / 400))
  after a result: R += K_eff * (outcome - p), K_eff = k * (1 + new_boost if the fighter has < 4 rated fights)
                  * (finish_mult if the fight ended inside the distance)
  debut rating = init (below the 1500 average: UFC debutants lose more than half their fights);
  inactivity: ratings regress toward 1500 by `decay` per year out.
Draws and no-contests do not change ratings.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import math
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import ROOT
from .fetch import get_json
from .odds import american_to_decimal, no_vig

PT = ZoneInfo("America/Los_Angeles")
ET = ZoneInfo("America/New_York")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
AN = "https://api.actionnetwork.com/web/v2/scoreboard/ufc?bookIds={books}&date={d}&periods=event"
AN_BOOKS = {15: "Consensus", 30: "Open", 68: "DraftKings", 69: "FanDuel", 71: "BetRivers", 75: "BetMGM",
            79: "bet365", 123: "Caesars", 247: "Unibet", 2988: "Fanatics", 1903: "Bally Bet", 2724: "Hard Rock"}
REAL = [123, 69, 68, 75, 79, 71, 247, 2988, 1903, 2724]           # display order: Caesars first, then FanDuel, DraftKings
PARAMS_FILE = ROOT / "calibration_ufc.json"
PAPER_FILE = ROOT / "bets" / "ufc_paper.json"
FIRST_YEAR = 2008
DEFAULT = {"k": 80.0, "init": 1450.0, "new_boost": 0.5, "finish_mult": 1.2, "decay": 0.25,
           "model_weight": 0.1, "min_ev": 0.03, "min_prob_gap": 0.04, "price_range": [-300, 250], "max_ev": 0.15,
           "finish_beta": 1.0}


# ------------------------------------------------------------------------------------------------ names
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("-", " ").replace("'", "").replace(".", "")
    s = re.sub(r"\b(jr|sr|ii|iii)\b", "", s)
    return re.sub(r"[^a-z ]+", "", re.sub(r"\s+", " ", s)).strip()


def same_fighter(a: str, b: str) -> bool:
    a, b = norm_name(a), norm_name(b)
    if not a or not b:
        return False
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    if ta[-1] == tb[-1] and ta[0][:1] == tb[0][:1]:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.85


# ------------------------------------------------------------------------------------------------ ESPN
def _segments(times: list[str]) -> dict[str, str]:
    u = sorted(set(t for t in times if t))
    out = {}
    for i, t in enumerate(reversed(u)):
        out[t] = "Main card" if i == 0 else ("Prelims" if i == 1 else "Early prelims")
    return out


def parse_events(payload: dict) -> list[dict]:
    rows = []
    for e in (payload or {}).get("events", []):
        comps = e.get("competitions", [])
        seg = _segments([c.get("date", "") for c in comps])
        venue = (e.get("venues") or [{}])[0]
        addr = venue.get("address") or {}
        vtxt = ", ".join(x for x in (venue.get("fullName"), addr.get("city"), addr.get("state") or addr.get("country")) if x)
        n = len(comps)
        for i, c in enumerate(comps):
            cs = sorted(c.get("competitors", []), key=lambda x: x.get("order", 0))
            if len(cs) != 2:
                continue
            st = c.get("status", {})
            done = bool(st.get("type", {}).get("completed"))
            win = "a" if cs[0].get("winner") else ("b" if cs[1].get("winner") else None)
            sched = int(((c.get("format") or {}).get("regulation") or {}).get("periods") or 3)
            judges = any(len((x.get("linescores") or [{}])[0].get("linescores", [])) for x in cs if x.get("linescores"))
            period = st.get("period") or 0
            clock = str(st.get("displayClock") or "0:00")
            try:
                mm, ss = clock.split(":")
                secs = int(mm) * 60 + int(float(ss))
            except Exception:
                secs = 0
            decision = bool(judges) or (period == sched and secs >= 300)
            rows.append({
                "event_id": e.get("id"), "event": e.get("name", ""), "event_start": e.get("date", ""),
                "venue": vtxt, "fight_id": c.get("id"), "fight_start": c.get("date", ""), "order": i,
                "is_last": i == n - 1, "card": seg.get(c.get("date", ""), "Main card"),
                "weight_class": (c.get("type") or {}).get("abbreviation", "").replace("W ", "Women's "),
                "a_id": cs[0].get("id"), "a_name": cs[0].get("athlete", {}).get("displayName", ""),
                "b_id": cs[1].get("id"), "b_name": cs[1].get("athlete", {}).get("displayName", ""),
                "a_record": ((cs[0].get("records") or [{}])[0]).get("summary", ""),
                "b_record": ((cs[1].get("records") or [{}])[0]).get("summary", ""),
                "completed": done, "winner": win if done else None, "sched_rounds": sched,
                "end_round": period if done else None, "fight_secs": ((period - 1) * 300 + secs) if done and period else None,
                "decision": decision if done else None,
            })
    return rows


def load_fights(today: dt.date | None = None, first_year: int = FIRST_YEAR) -> pd.DataFrame:
    today = today or dt.datetime.now(PT).date()
    years = list(range(first_year, today.year + 1))

    def one(y):
        age = None if y < today.year - 1 or (y == today.year - 1 and today.month > 1) else 3 * 3600
        return get_json(f"{ESPN}?dates={y}", "espn_ufc", max_age_s=age, source="ESPN UFC scoreboard")
    with ThreadPoolExecutor(6) as ex:
        payloads = list(ex.map(one, years))
    cur = get_json(ESPN, "espn_ufc", max_age_s=1800, source="ESPN UFC scoreboard")
    rows = [r for p in payloads + [cur] for r in parse_events(p)]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates("fight_id", keep="last")
    df["t"] = pd.to_datetime(df.fight_start, utc=True, errors="coerce")
    return df.sort_values(["t", "order"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ Elo
def fit_elo(fights: pd.DataFrame, prm: dict) -> tuple[pd.DataFrame, dict]:
    """Walk forward through fights in time order. Returns the fights with the pre-fight p_a (no lookahead) and the
    final state {fighter_id: (rating, n_fights, last_time)}."""
    k, init, nb, fm, decay = prm["k"], prm["init"], prm["new_boost"], prm["finish_mult"], prm["decay"]
    R: dict = {}
    out_p, out_n = [], []
    for r in fights.itertuples(index=False):
        t = r.t
        pre = []
        for fid in (r.a_id, r.b_id):
            if fid in R:
                rt, n, last = R[fid]
                yrs = max((t - last).days, 0) / 365.25 if last is not None and t is not None else 0
                if yrs > 0.75:                      # long layoff: regress toward the average
                    rt = 1500 + (rt - 1500) * (1 - decay) ** (yrs - 0.75)
            else:
                rt, n = init, 0
            pre.append((rt, n))
        (ra, na), (rb, nb_) = pre
        p = 1 / (1 + 10 ** (-(ra - rb) / 400))
        out_p.append(p)
        out_n.append(min(na, nb_))
        if r.completed and r.winner in ("a", "b"):
            y = 1.0 if r.winner == "a" else 0.0
            mult = fm if r.decision is False else 1.0
            ka = k * (1 + (nb if na < 4 else 0)) * mult
            kb = k * (1 + (nb if nb_ < 4 else 0)) * mult
            R[r.a_id] = (ra + ka * (y - p), na + 1, t)
            R[r.b_id] = (rb - kb * (y - p), nb_ + 1, t)
        elif r.completed:
            R[r.a_id] = (ra, na + 1, t)
            R[r.b_id] = (rb, nb_ + 1, t)
    f = fights.copy()
    f["p_a"] = out_p
    f["min_prior_fights"] = out_n
    return f, R


def logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune_elo(fights: pd.DataFrame, start: str, end: str, base: dict | None = None) -> tuple[dict, list]:
    """Grid search on the log loss of fights in [start, end] (results only; ratings warm up from 2008)."""
    import itertools
    base = {**DEFAULT, **(base or {})}
    trials, best = [], None
    sel = lambda f: f[(f.t >= pd.Timestamp(start, tz="UTC")) & (f.t < pd.Timestamp(end, tz="UTC")) & f.winner.notna()]
    for k, init, nb, fm, dc in itertools.product([40, 60, 80, 110], [1400, 1450, 1500], [0.0, 0.5, 1.0],
                                                  [1.0, 1.3], [0.1, 0.3]):
        prm = {**base, "k": k, "init": init, "new_boost": nb, "finish_mult": fm, "decay": dc}
        f, _ = fit_elo(fights, prm)
        s = sel(f)
        ll = logloss(s.p_a, (s.winner == "a").astype(float))
        trials.append({"k": k, "init": init, "new_boost": nb, "finish_mult": fm, "decay": dc, "logloss": round(ll, 5)})
        if best is None or ll < best[0]:
            best = (ll, prm)
    return best[1], sorted(trials, key=lambda x: x["logloss"])[:10]


# ------------------------------------------------------------------------------------------------ finishes
def finish_features(fights: pd.DataFrame, prior_n: float = 4.0) -> pd.DataFrame:
    """Pre-fight finish propensity per fighter (share of his completed fights that ended inside the distance,
    shrunk toward the weight-class rate with `prior_n` pseudo-fights). Walk-forward."""
    hist: dict = {}
    wc_hist: dict = {}
    fa, fb, base = [], [], []
    for r in fights.itertuples(index=False):
        wc = r.weight_class
        w = wc_hist.get(wc, [0, 0])
        b = (w[0] + 0.5 * 20) / (w[1] + 20)
        out = []
        for fid in (r.a_id, r.b_id):
            h = hist.get(fid, [0, 0])
            out.append((h[0] + prior_n * b) / (h[1] + prior_n))
        fa.append(out[0]); fb.append(out[1]); base.append(b)
        if r.completed and r.decision is not None and r.winner is not None:
            fin = 0 if r.decision else 1
            for fid in (r.a_id, r.b_id):
                h = hist.setdefault(fid, [0, 0]); h[0] += fin; h[1] += 1
            w = wc_hist.setdefault(wc, [0, 0]); w[0] += fin; w[1] += 1
    f = fights.copy()
    f["fin_a"], f["fin_b"], f["fin_base"] = fa, fb, base
    return f


def p_finish(row, beta: float = 1.0) -> float:
    """Chance the fight ends inside the distance: logit(base) + beta * (logit(avg fighter rate) - logit(base))."""
    lg = lambda p: math.log(max(min(p, 0.999), 0.001) / (1 - max(min(p, 0.999), 0.001)))
    b = row["fin_base"]
    avg = (row["fin_a"] + row["fin_b"]) / 2
    z = lg(b) + beta * (lg(avg) - lg(b))
    return 1 / (1 + math.exp(-z))


def p_over_rounds(p_fin: float, line: float, sched: int, hazard: np.ndarray | None = None) -> float:
    """P(fight lasts past `line` rounds, e.g. 2.5 = past 2:30 of round 3). Finishes are spread over the scheduled
    time with the empirical hazard (default: 40% of finishes in round 1, decreasing after)."""
    total = sched * 300
    cut = line * 300
    if hazard is None:
        hazard = np.array([0.42, 0.28, 0.2, 0.06, 0.04])[:sched]
    hz = hazard[:sched] / hazard[:sched].sum()
    # share of finishes before the cut, uniform inside each round
    before = 0.0
    for i, h in enumerate(hz):
        lo, hi = i * 300, (i + 1) * 300
        before += h * max(0.0, min(cut, hi) - lo) / 300
    if cut >= total:
        before = 1.0
    return 1 - p_fin * before


# ------------------------------------------------------------------------------------------------ odds
def _an_payload(d: dt.date, today: dt.date):
    age = None if d < today - dt.timedelta(days=2) else 600
    return get_json(AN.format(books=",".join(map(str, AN_BOOKS)), d=f"{d:%Y%m%d}"), "an_ufc", max_age_s=age,
                    source="Action Network ufc odds")


def an_odds(dates: list[dt.date], today: dt.date) -> list[dict]:
    """Per AN fight: names, start, per-book moneylines {book_id: (odds_1, odds_2)}, rounds totals, method/round."""
    with ThreadPoolExecutor(4) as ex:
        payloads = list(ex.map(lambda d: _an_payload(d, today), sorted(set(dates))))
    out, seen = [], set()
    for p in payloads:
        for c in (p or {}).get("competitions", []):
            if c["id"] in seen:
                continue
            seen.add(c["id"])
            comp = {x["id"]: x["player"]["full_name"] for x in c.get("competitors", [])}
            ids = list(comp)
            if len(ids) != 2:
                continue
            books, totals = {}, {}
            for bk, m in (c.get("markets") or {}).items():
                ev = m.get("event", {})
                ml = {o.get("competitor_id"): o.get("odds") for o in ev.get("moneyline", []) if not o.get("is_live")}
                if ids[0] in ml and ids[1] in ml and ml[ids[0]] and ml[ids[1]]:
                    books[int(bk)] = (float(ml[ids[0]]), float(ml[ids[1]]))
                tt = {}
                for o in ev.get("total", []):
                    if o.get("is_live"):
                        continue
                    tt.setdefault(o.get("value"), {})[o.get("side")] = o.get("odds")
                for v, sides in tt.items():
                    if "over" in sides and "under" in sides:
                        totals.setdefault(int(bk), {})[float(v)] = (float(sides["over"]), float(sides["under"]))
            bx = c.get("boxscore") or {}
            out.append({"an_id": c["id"], "start": c.get("start_time", ""), "n1": comp[ids[0]], "n2": comp[ids[1]],
                        "id1": ids[0], "id2": ids[1], "books": books, "totals": totals,
                        "winner_name": comp.get(c.get("winning_competitor_id")), "method": bx.get("method"),
                        "status": c.get("status")})
    return out


def _orient(fight: dict, an_rows: list[dict]):
    """Find the AN fight for an ESPN fight; returns (row, swapped) with prices oriented as (fighter_a, fighter_b)."""
    for r in an_rows:
        if same_fighter(fight["a_name"], r["n1"]) and same_fighter(fight["b_name"], r["n2"]):
            return r, False
        if same_fighter(fight["a_name"], r["n2"]) and same_fighter(fight["b_name"], r["n1"]):
            return r, True
    return None, False


def market_summary(r: dict | None, swapped: bool) -> dict:
    """Median no-vig p(A) over real books, median prices, best prices, per-book table, open, rounds total."""
    out = {"books": [], "p_mkt_a": None}
    if not r:
        return out
    bk = {b: ((v[1], v[0]) if swapped else v) for b, v in r["books"].items()}
    real = {b: v for b, v in bk.items() if b in REAL and abs(v[0]) >= 100 and abs(v[1]) >= 100}
    if real:
        nv = [no_vig(a, b_)[0] for a, b_ in real.values()]
        med = float(np.median(nv))
        ok = {b: v for b, v in real.items() if abs(no_vig(*v)[0] - med) <= 0.05}
        ok = ok or real
        out["p_mkt_a"] = med
        out["best_a"] = max(ok.items(), key=lambda kv: american_to_decimal(kv[1][0]))
        out["best_b"] = max(ok.items(), key=lambda kv: american_to_decimal(kv[1][1]))
        out["n_books"] = len(real)
    elif 15 in bk:
        out["p_mkt_a"] = no_vig(*bk[15])[0]
    if 30 in bk:
        out["open"] = bk[30]
    out["books"] = [{"book": AN_BOOKS[b], "a": f"{int(bk[b][0]):+d}", "b": f"{int(bk[b][1]):+d}"} for b in REAL if b in bk]
    out["prices"] = bk
    # rounds total: the most quoted line among real books (fall back to consensus)
    lines = {}
    for b, tt in r.get("totals", {}).items():
        if b in REAL or b == 15:
            for v, ou in tt.items():
                lines.setdefault(v, []).append(ou)
    if lines:
        v = max(lines, key=lambda x: len(lines[x]))
        nv = [no_vig(o, u)[0] for o, u in lines[v] if abs(o) >= 100 and abs(u) >= 100]
        if nv:
            out["rounds_line"], out["p_over_mkt"] = v, float(np.median(nv))
    return out


def fair_line(p: float) -> str:
    p = min(max(p, 0.01), 0.99)
    v = -100 * p / (1 - p) if p >= 0.5 else 100 * (1 - p) / p
    return f"{int(round(v)):+d}"


def ev(p: float, price: float) -> float:
    return p * (american_to_decimal(price) - 1) - (1 - p)


# ------------------------------------------------------------------------------------------------ params
def load_params() -> dict:
    p = dict(DEFAULT)
    if PARAMS_FILE.exists():
        try:
            p.update(json.loads(PARAMS_FILE.read_text()).get("params", {}))
        except Exception:
            pass
    return p


# ------------------------------------------------------------------------------------------------ live feed
def _pt_iso(utc: str) -> str:
    try:
        t = pd.Timestamp(utc).tz_convert(PT)
        return t.strftime("%Y-%m-%dT%H:%M") + t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:]
    except Exception:
        return ""


def _pct(p) -> str:
    return "-" if p is None or (isinstance(p, float) and math.isnan(p)) else f"{100 * p:.0f}%"


def _paper() -> list[dict]:
    if PAPER_FILE.exists():
        try:
            return json.loads(PAPER_FILE.read_text())
        except Exception:
            return []
    return []


def _save_paper(rows: list[dict]):
    PAPER_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PAPER_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(PAPER_FILE)


def upcoming(today: dt.date, days: int = 14) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(all fights incl. history with pre-fight p_a, the upcoming fights in the next `days` days, params)."""
    prm = load_params()
    fights = load_fights(today)
    if fights.empty:
        return fights, fights, prm
    f, _ = fit_elo(fights, prm)
    f = finish_features(f)
    now = pd.Timestamp.now(tz="UTC")
    up = f[(~f.completed) & (f.t >= now - pd.Timedelta(hours=8)) & (f.t <= now + pd.Timedelta(days=days))
           & f.event.str.startswith("UFC")]
    return f, up, prm


def fight_rows(up: pd.DataFrame, prm: dict, today: dt.date) -> list[dict]:
    """Model + market for each upcoming fight (plain values; formatting happens in build_doc)."""
    if up.empty:
        return []
    dates = sorted(set(up.t.dt.tz_convert(ET).dt.date) | set((up.t - pd.Timedelta(hours=6)).dt.tz_convert(ET).dt.date))
    an_rows = an_odds(dates, today)
    w = float(prm.get("model_weight", 0.1))
    hz = prm.get("hazard") or {}
    out = []
    for _, r in up.iterrows():
        row, sw = _orient(r, an_rows)
        m = market_summary(row, sw)
        pa = float(r.p_a)
        rec = {"fight": r, "p_a": pa, "m": m, "pick": None}
        pm = m.get("p_mkt_a")
        if pm is not None and m.get("best_a"):
            lo, hi = prm["price_range"]
            for side, p_m, p_k, best in (("a", pa, pm, m["best_a"]), ("b", 1 - pa, 1 - pm, m["best_b"])):
                price = best[1][0] if side == "a" else best[1][1]
                p = w * p_m + (1 - w) * p_k
                e = ev(p, price)
                rec[f"ev_{side}"] = e
                if (e >= prm["min_ev"] and (p_m - p_k) >= prm["min_prob_gap"] and lo <= price <= hi and e <= prm["max_ev"]
                        and r.min_prior_fights >= 2):
                    rec["pick"] = {"side": side, "price": price, "book": AN_BOOKS[best[0]], "p": p, "ev": e,
                                   "p_model": p_m, "p_mkt": p_k}
        pf = p_finish(r, prm.get("finish_beta", 1.0))
        rec["p_finish"] = pf
        if m.get("rounds_line") is not None:
            rec["p_over_model"] = p_over_rounds(pf, m["rounds_line"], int(r.sched_rounds),
                                                np.array(hz[str(int(r.sched_rounds))]) if str(int(r.sched_rounds)) in hz else None)
        out.append(rec)
    return out


def log_paper(rows: list[dict], today: dt.date) -> int:
    """Log each flagged pick once (price at the time it was first flagged) for paper tracking."""
    book = _paper()
    have = {b["fight_id"] for b in book}
    n = 0
    for rec in rows:
        pk, r = rec["pick"], rec["fight"]
        if not pk or r.fight_id in have:
            continue
        name = r.a_name if pk["side"] == "a" else r.b_name
        book.append({"fight_id": r.fight_id, "event": r.event, "date": pd.Timestamp(r.t).tz_convert(PT).date().isoformat(),
                     "fight": f"{r.a_name} vs {r.b_name}", "fighter": name, "side": pk["side"], "price": pk["price"],
                     "book": pk["book"], "p_model": round(pk["p_model"], 4), "p_mkt": round(pk["p_mkt"], 4),
                     "logged_at": dt.datetime.now(PT).isoformat(timespec="seconds"), "result": None})
        n += 1
    if n:
        _save_paper(book)
    return n


def settle_paper(today: dt.date | None = None) -> dict:
    """Grade logged picks from ESPN results; closing price from Action Network for CLV. Returns counts."""
    today = today or dt.datetime.now(PT).date()
    book = _paper()
    open_ = [b for b in book if not b.get("result")]
    if not open_:
        return {"settled": 0, "open": 0}
    fights = load_fights(today, first_year=today.year - 1).set_index("fight_id")
    an_cache = {}
    n = 0
    for b in open_:
        if b["fight_id"] not in fights.index:
            continue
        r = fights.loc[b["fight_id"]]
        if not r.completed:
            continue
        if r.winner is None or (isinstance(r.winner, float) and pd.isna(r.winner)):
            b["result"] = "P"            # draw / no contest: stake returned
        else:
            b["result"] = "W" if r.winner == b["side"] else "L"
        d = pd.Timestamp(r.t).tz_convert(ET).date()
        if d not in an_cache:
            an_cache[d] = an_odds([d], today)
        row, sw = _orient(r, an_cache[d])
        m = market_summary(row, sw)
        if m.get("p_mkt_a") is not None:
            pc = m["p_mkt_a"] if b["side"] == "a" else 1 - m["p_mkt_a"]
            b["close_p"] = round(pc, 4)
            b["clv_pct"] = round(100 * (pc * american_to_decimal(b["price"]) - 1), 2)
        b["units"] = round(american_to_decimal(b["price"]) - 1, 3) if b["result"] == "W" else (-1.0 if b["result"] == "L" else 0.0)
        n += 1
    _save_paper(book)
    return {"settled": n, "open": sum(1 for b in book if not b.get("result"))}


def record() -> tuple[dict, list[dict]]:
    book = [b for b in _paper() if b.get("result")]
    w = sum(b["result"] == "W" for b in book)
    l_ = sum(b["result"] == "L" for b in book)
    p = sum(b["result"] == "P" for b in book)
    units = sum(float(b.get("units", 0)) for b in book)
    risked = w + l_
    rec = {"wins": str(w), "losses": str(l_), "pushes": str(p), "units": f"{units:+.2f}",
           "roi": f"{100 * units / risked:+.1f}%" if risked else "-"}
    recent = [{"date": b["date"], "fight": b["fight"], "pick": f"{b['fighter']} ML {int(b['price']):+d}",
               "result": {"W": "Win", "L": "Loss", "P": "Push (draw or no contest)"}[b["result"]]}
              for b in sorted(book, key=lambda x: x["date"], reverse=True)[:25]]
    return rec, recent


def build_doc(rows: list[dict], prm: dict) -> dict:
    from .feed import now_utc_iso, plain
    events = {}
    verdict = ""
    if PARAMS_FILE.exists():
        try:
            verdict = json.loads(PARAMS_FILE.read_text()).get("verdict", "")
        except Exception:
            pass
    for rec in sorted(rows, key=lambda x: (x["fight"].event_start, -x["fight"].order)):
        r, m = rec["fight"], rec["m"]
        ev_ = events.setdefault(r.event_id, {"event": plain(r.event), "date": _pt_iso(r.event_start),
                                             "venue": plain(r.venue) or "-", "fights": []})
        pa = rec["p_a"]
        pm = m.get("p_mkt_a")
        prices = m.get("prices") or {}
        med_a = med_b = "-"
        real = [v for b, v in prices.items() if b in REAL]
        if real:
            from .actionnetwork import _median_price
            med_a, med_b = f"{int(_median_price([v[0] for v in real])):+d}", f"{int(_median_price([v[1] for v in real])):+d}"
        elif 15 in prices:
            med_a, med_b = f"{int(prices[15][0]):+d}", f"{int(prices[15][1]):+d}"
        pk = rec["pick"]
        if pk:
            name = r.a_name if pk["side"] == "a" else r.b_name
            pick = f"{name} ML {int(pk['price']):+d} ({pk['book']})"
            conf = "medium" if pk["ev"] >= 0.06 else "lean"
            reasoning = (f"locksAI rating gives {name} {100 * pk['p_model']:.0f}% vs market no-vig {100 * pk['p_mkt']:.0f}%; "
                         f"blended {100 * pk['p']:.0f}% (model weight {prm.get('model_weight', 0.1):.2f}); "
                         f"expected value {100 * pk['ev']:+.1f}% at the best price.")
            risk = ("Paper pick only. In the 2026 backtest the closing market beat locksAI on every measure; "
                    "this is not a proven edge. Check news (weight cut, short-notice replacement).")
        else:
            pick, conf, reasoning = "", "", ""
            risk = "No pick: no qualifying edge against the market." if pm is not None else "No odds posted yet."
        notes = []
        if r.min_prior_fights < 2:
            notes.append("a fighter has fewer than 2 rated fights, rating is mostly a prior")
        notes.append(f"goes the distance (model, information only): {_pct(1 - rec['p_finish'])}")
        if m.get("rounds_line") is not None and m.get("p_over_mkt") is not None:
            notes.append(f"over {m['rounds_line']:g} rounds: market {_pct(m['p_over_mkt'])}, model {_pct(rec.get('p_over_model'))} "
                         "(rounds model not adopted: it lost to the market in the backtest)")
        if rec.get("ev_a") is not None:
            notes.append(f"edge = expected value at the best book price using locksAI blended {prm.get('model_weight', 0.1):.2f} "
                         "with the market no-vig chance (win % shown is the raw rating)")
        if m.get("n_books"):
            notes.append(f"{m['n_books']} books quoted")
        ev_["fights"].append({
            "card": r.card, "weight_class": plain(r.weight_class) or "-",
            "fighter_a": plain(r.a_name), "fighter_b": plain(r.b_name),
            "a_win_prob": _pct(pa), "b_win_prob": _pct(1 - pa),
            "model_line_a": fair_line(pa), "model_line_b": fair_line(1 - pa),
            "market_a": med_a, "market_b": med_b,
            "edge_a": f"{100 * rec['ev_a']:+.1f}%" if rec.get("ev_a") is not None else "-",
            "edge_b": f"{100 * rec['ev_b']:+.1f}%" if rec.get("ev_b") is not None else "-",
            "books": m.get("books", []),
            "pick": plain(pick), "confidence": conf, "reasoning": plain(reasoning), "risk": plain(risk),
            "note": plain("; ".join(notes)),
        })
    order = {"Main card": 0, "Prelims": 1, "Early prelims": 2}
    for e in events.values():
        e["fights"].sort(key=lambda x: order.get(x["card"], 3))
    rec_, recent = record()
    picks, picks_note = build_picks(rows, prm)
    return {"updated_at": now_utc_iso(), "events": list(events.values()), "record": rec_, "recent": recent,
            "picks": picks, "picks_note": picks_note}


PICK_KEYS = ["fighter", "opponent", "event", "card", "weight_class", "fight_time", "market", "price", "book", "model_prob",
             "market_prob", "blended_prob", "edge", "confidence", "reason", "risk", "label"]
BIG_GAP = 0.15  # raw model vs market gap (probability) above which the pick is labelled low confidence and warned


def build_picks(rows: list[dict], prm: dict, now: pd.Timestamp | None = None) -> tuple[list[dict], str]:
    """ufc.json picks: upcoming fights where the rating plus market rules (min EV, min probability gap, price range,
    at least 2 rated fights per fighter) all pass. Moneyline only: the rounds/method model is not adopted (it lost to the
    market in the backtest), so no method or total picks are published. Returns (picks, note)."""
    from .feed import plain
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    w = float(prm.get("model_weight", 0.1))
    picks = []
    for rec in rows:
        pk, r = rec.get("pick"), rec["fight"]
        if not pk:
            continue
        if pd.Timestamp(r.t) <= now:
            continue  # already started
        name, opp = (r.a_name, r.b_name) if pk["side"] == "a" else (r.b_name, r.a_name)
        gap = pk["p_model"] - pk["p_mkt"]
        big = gap >= BIG_GAP
        conf = "Low-medium" if (pk["ev"] >= 0.06 and not big) else "Low"
        reason = (f"locksAI rating gives {name} {100 * pk['p_model']:.0f}% vs market no-vig {100 * pk['p_mkt']:.0f}%; "
                  f"blended {100 * pk['p']:.0f}% (model weight {w:.2f}), so the price pays about {100 * pk['ev']:+.1f}% "
                  f"expected value at {pk['book']}.")
        risk = ("Paper pick only: in the 2026 backtest the closing market beat locksAI on every measure, so this is not a proven edge. "
                "Check weigh-in and news (weight miss, short-notice change).")
        if big:
            risk = (f"The raw model is {100 * gap:.0f} points above the market, which usually means the rating is missing "
                    "information (division change, layoff, injury). " + risk)
        picks.append({
            "fighter": plain(name), "opponent": plain(opp), "event": plain(r.event), "card": r.card,
            "weight_class": plain(r.weight_class) or "-", "fight_time": _pt_iso(r.t), "market": "Moneyline",
            "price": f"{int(pk['price']):+d}", "book": pk["book"], "model_prob": _pct(pk["p_model"]),
            "market_prob": _pct(pk["p_mkt"]), "blended_prob": _pct(pk["p"]),
            "edge": f"{100 * pk['ev']:+.1f}% expected value at the best price",
            "confidence": conf, "reason": plain(reason), "risk": plain(risk),
            "label": plain(f"{name} moneyline {int(pk['price']):+d} {pk['book']} vs {opp}"),
        })
    picks.sort(key=lambda x: x["fight_time"])
    if picks:
        note = (f"{len(picks)} paper pick(s) from locksAI fight ratings blended {w:.2f} with the market no-vig chance. "
                "Moneyline only. Closing lines beat locksAI in the backtest; treat these as low confidence estimates.")
    else:
        note = "No UFC pick: no upcoming fight passes the edge, price and rating checks right now."
    return picks, plain(note)


UFC_FIGHT_KEYS = ["card", "weight_class", "fighter_a", "fighter_b", "a_win_prob", "b_win_prob", "model_line_a",
                  "model_line_b", "market_a", "market_b", "edge_a", "edge_b", "books", "pick", "confidence", "reasoning",
                  "risk", "note"]


def validate(doc: dict) -> list[str]:
    from .feed import _SECRETISH, plain
    e = []
    ok = lambda v: isinstance(v, str) and plain(v) == v
    base = ["updated_at", "events", "record", "recent"]
    if list(doc) not in (base, base + ["picks", "picks_note"]):
        e.append(f"ufc: top keys {list(doc)}")
    if "picks" in doc:
        if not ok(doc.get("picks_note")):
            e.append("ufc.picks_note")
        for i, pk in enumerate(doc["picks"]):
            if list(pk) != PICK_KEYS or not all(ok(v) for v in pk.values()):
                e.append(f"ufc.picks[{i}]")
            elif not re.fullmatch(r"[+-]\d{3,4}", pk["price"]) or pk["confidence"] not in ("Low", "Low-medium", "Medium"):
                e.append(f"ufc.picks[{i}] price/confidence")
    if not (isinstance(doc.get("updated_at"), str) and doc["updated_at"].endswith("Z")):
        e.append("ufc: updated_at")
    for i, ev_ in enumerate(doc.get("events", [])):
        if list(ev_) != ["event", "date", "venue", "fights"]:
            e.append(f"ufc.events[{i}] keys")
        for k in ("event", "date", "venue"):
            if not ok(ev_.get(k)):
                e.append(f"ufc.events[{i}].{k}")
        for j, f in enumerate(ev_.get("fights", [])):
            if list(f) != UFC_FIGHT_KEYS:
                e.append(f"ufc.events[{i}].fights[{j}] keys")
            if f.get("card") not in ("Main card", "Prelims", "Early prelims"):
                e.append(f"ufc.events[{i}].fights[{j}].card")
            for k in UFC_FIGHT_KEYS:
                if k == "books":
                    for b in f["books"]:
                        if list(b) != ["book", "a", "b"] or not all(ok(v) for v in b.values()):
                            e.append(f"ufc.events[{i}].fights[{j}].books")
                elif not ok(f.get(k)):
                    e.append(f"ufc.events[{i}].fights[{j}].{k}")
    if list(doc.get("record", {})) != ["wins", "losses", "pushes", "units", "roi"] or not all(ok(v) for v in doc["record"].values()):
        e.append("ufc.record")
    for i, r in enumerate(doc.get("recent", [])):
        if list(r) != ["date", "fight", "pick", "result"] or not all(ok(v) for v in r.values()):
            e.append(f"ufc.recent[{i}]")
    blob = json.dumps(doc)
    if "<" in blob or ">" in blob:
        e.append("ufc: HTML")
    if _SECRETISH.search(blob):
        e.append("ufc: secret-looking text")
    if "NaN" in blob or "undefined" in blob:
        e.append("ufc: NaN/undefined")
    return e


def export(out_dir: Path, today: dt.date | None = None, log: bool = True) -> tuple[Path, dict]:
    """Build, validate and atomically write ufc.json. Returns (path, summary)."""
    import os
    today = today or dt.datetime.now(PT).date()
    _, up, prm = upcoming(today)
    rows = fight_rows(up, prm, today)
    logged = log_paper(rows, today) if log else 0
    doc = build_doc(rows, prm)
    errs = validate(doc)
    if errs:
        raise ValueError("ufc.json failed validation: " + "; ".join(errs[:10]))
    p = Path(out_dir) / "ufc.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, p)
    return p, {"events": len(doc["events"]), "fights": sum(len(e["fights"]) for e in doc["events"]),
               "picks": sum(1 for e in doc["events"] for f in e["fights"] if f["pick"]), "logged": logged}
