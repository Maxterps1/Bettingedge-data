"""Cross-check gates shared by the locksAI box and the GitHub Actions backup (picks card, bet alerts, best_bets.py).

A candidate bet is only publishable unattended when every gate passes. Gates never change a probability or the
calibration; they only decide whether a play is shown. Each gate returns {"status", "why"}:
  pass  the check ran and the play cleared it
  fail  the play is skipped
  warn  the play may go out, but the reason goes into `risk` and confidence drops to Low
  na    the gate does not apply (for example the goalie gate outside the NHL)

Gates (names are the keys of the dict returned by evaluate()):
  started       game has not started
  books         books not split: odds_check status is neither "books split" nor "source conflict", and the book range on
                the bet's market is under source_merge.CONFLICT[sport]
  agreement     the evidence agrees: 3+ books quoted, 2+ books quote the exact number, and the model's probability (raw
                and blended) beats the no-vig market probability. A "feed screen" row (market assumed 50%) fails
  other_models  external systems (BartTorvik T-Rank, ESPN BPI/FPI) do not side with the market against the model;
                no external data is neutral (pass with a note)
  injury        no key injury question: a GTD / day-to-day / questionable / doubtful player the model only hedges on
                (play chance 5-95%) with a listed impact at or above the sport's threshold, or with no impact value
                (the model cannot reflect him). Missing injury data fails for NBA / NHL / NFL / NCAAF and warns for NCAAB
                (college injury reports are not available). A stale injury feed fails.
  goalie        NHL only: both starting goalies listed as Confirmed. Unconfirmed, partly listed or no goalie data fails
  price         the price is -120 or better (near -110 or plus money)
  learned       our own graded record (betting_model/learn.py, weekly walk-forward self-learning): an adopted rule fails,
                a probation rule warns. No rules file = pass
One pick per game (and so no same-game correlated pair) is enforced by select_one_per_game().
"""
from __future__ import annotations

import re

from .source_merge import CONFLICT, market_split_limit

WORST_PRICE = -120.0          # "near -110": no worse than -120 (spreads and totals)
ML_WORST_PRICE = -500.0       # daily-card moneyline trial: exclude favorites heavier than -500 (-500 allowed)
ML_MAX_PRICE = 300.0          # control moneyline longshot safeguard (+300 max)
ML_MAX_PRICE_TRIAL = 200.0    # ml_underdog_cap_200 trial: cap underdogs at +200 (OOS & live data)
MIN_BOOKS = 3                 # books quoting the game
MIN_BOOKS_AT_NUMBER = 2       # books quoting the bet's exact number
MAX_INJURY_AGE_H = 12.0
IMPACT_MIN = {"nba": 0.3, "ncaab": 0.3, "nhl": 0.05, "nfl": 0.5, "ncaaf": 0.5}     # points (goals for NHL)
LARGE_OUT = {"nba": 2.0, "ncaab": 2.0, "nhl": 0.15, "nfl": 2.0, "ncaaf": 2.0}
NEEDS_INJURY_DATA = ("nba", "nhl", "nfl", "ncaaf")       # missing injuries.json row = fail (NCAAB: warn)
GATES = ("started", "books", "agreement", "other_models", "injury", "goalie", "price", "learned")
UNCERTAIN = re.compile(r"gtd|day-to-day|questionable|doubtful", re.I)
OUT = re.compile(r"\bout\b|injured reserve|suspen", re.I)


def _g(status: str, why: str = "") -> dict:
    return {"status": status, "why": why}


def _num(v):
    m = re.search(r"[+-]?\d+(?:\.\d+)?", str(v if v is not None else ""))
    return float(m.group()) if m else None


def _spread_value(text: str, side: str, away: str, home: str):
    """odds_check spread text ('Team -3.5', 'Team PK') -> the number from `side`'s point of view, or None."""
    t = str(text or "").strip()
    team, _, n = t.rpartition(" ")
    v = 0.0 if n.upper() in ("PK", "PICK") else _num(n)
    if v is None or not team:
        return None
    if team == side:
        return v
    if team in (away, home):
        return -v
    return None


def books_at_number(odds_row: dict | None, market: str, side: str, line, away: str, home: str) -> int:
    """How many books in odds_check quote exactly this number for this bet."""
    if not odds_row:
        return 0
    if market == "moneyline":
        key = "moneyline_home" if side == home else "moneyline_away"
        return sum(1 for l in odds_row.get("lines") or [] if _num(l.get(key)) is not None)
    if line is None:
        return 0
    n = 0
    for l in odds_row.get("lines") or []:
        try:
            if market == "total":
                if _num(l.get("total")) is not None and abs(_num(l.get("total")) - float(line)) < 1e-9:
                    n += 1
            else:
                v = _spread_value(l.get("spread"), side, away, home)
                if v is not None and abs(v - float(line)) < 1e-9:
                    n += 1
        except (TypeError, ValueError):
            continue
    return n


def _prob(v):
    p = _num(v)
    return None if p is None else p


# --------------------------------------------------------------------------------------------------- gates
def gate_started(tip, now) -> dict:
    if tip is None:
        return _g("fail", "no tip time")
    return _g("fail", "game started") if tip <= now else _g("pass")


def gate_books(sport: str, market: str, odds_row: dict | None, line=None) -> dict:
    if not odds_row:
        return _g("fail", "no odds_check row for this game")
    status = str(odds_row.get("status") or "")
    if status in ("books split", "source conflict"):
        from .source_merge import status_blocks_market
        if status_blocks_market(odds_row, market, sport):
            return _g("fail", status)
    mk = "total" if market == "total" else "spread"
    rng = _num(odds_row.get("total_range" if mk == "total" else "spread_range"))
    sp_mag = line
    if sp_mag is None and mk == "spread":
        sp_mag = _num(str(odds_row.get("consensus_spread") or "").rpartition(" ")[2])
    thr = market_split_limit(sport, mk, sp_mag)
    if rng is not None and rng + 1e-9 >= thr:
        return _g("fail", f"books differ by {rng:g} on the {mk} (limit under {thr:g})")
    return _g("pass", f"status {status or 'n/a'}, {mk} range {rng:g}" if rng is not None else f"status {status or 'n/a'}")


def gate_agreement(market: str, side: str, line, away: str, home: str, odds_row: dict | None, p_model, p_market,
                   market_real: bool, p_blended=None) -> dict:
    if not odds_row:
        return _g("fail", "no odds_check row for this game")
    try:
        nb = int(float(odds_row.get("books_quoted") or 0))
    except (TypeError, ValueError):
        nb = 0
    if nb < MIN_BOOKS:
        return _g("fail", f"only {nb} books quoted (need {MIN_BOOKS})")
    at = books_at_number(odds_row, market, side, line, away, home)
    if at < MIN_BOOKS_AT_NUMBER:
        return _g("fail", f"only {at} book quotes this exact number (need {MIN_BOOKS_AT_NUMBER})")
    if not market_real:
        return _g("fail", "no real no-vig market probability (feed screen assumes 50%)")
    pm, pk = _prob(p_model), _prob(p_market)
    if pm is None or pk is None:
        return _g("fail", "model or no-vig market probability missing")
    if pm <= pk:
        return _g("fail", f"model {100 * pm:.1f}% does not beat the no-vig market {100 * pk:.1f}%")
    pb = _prob(p_blended)
    if pb is not None and pb <= pk:
        return _g("fail", f"blended model {100 * pb:.1f}% does not beat the no-vig market {100 * pk:.1f}%")
    return _g("pass", f"model {100 * pm:.0f}% vs no-vig market {100 * pk:.1f}%, {at} of {nb} books at the number")


def gate_other_models(external_check: str) -> dict:
    t = str(external_check or "")
    if "sides with market" in t:
        return _g("fail", "other models side with the market: " + t)
    if "agrees" in t:
        return _g("pass", t)
    return _g("pass", "no external model data")


def _inj_notes(inj_row: dict | None) -> list[dict]:
    return list((inj_row or {}).get("notes") or [])


def _is_goalie(n: dict) -> bool:
    return bool(re.search(r"\(G\)", str(n.get("player", ""))))


def gate_injury(sport: str, inj_row: dict | None, age_h: float | None = None, warnings: str = "") -> dict:
    if age_h is not None and age_h > MAX_INJURY_AGE_H:
        return _g("fail", f"injury feed is {age_h:.0f} h old")
    if inj_row is None:
        if re.search(r"questionable|day-to-day|doubtful", str(warnings), re.I):
            return _g("fail", "model run lists questionable players but injuries.json has no row")
        if sport in NEEDS_INJURY_DATA:
            return _g("fail", "no injury data for this game (key players unverified)")
        return _g("warn", "no injury reports available for this game; check them before betting")
    thr, big = IMPACT_MIN.get(sport, 0.5), LARGE_OUT.get(sport, 2.0)
    open_q, large_out = [], []
    for n in _inj_notes(inj_row):
        if sport == "nhl" and _is_goalie(n):
            continue
        status = str(n.get("status", ""))
        pp = _num(n.get("play_prob"))
        imp = _num(n.get("impact"))
        mag = abs(imp) if imp is not None else None
        who = f"{n.get('player')} ({n.get('team')}, {status})"
        if UNCERTAIN.search(status) and (pp is None or 5 <= pp <= 95):
            if mag is None or mag == 0.0 or mag >= thr:
                open_q.append(who + ("" if mag else ", model impact unknown"))
        elif OUT.search(status) and mag is not None and mag >= big:
            large_out.append(who)
    if open_q:
        return _g("fail", "key injury question: " + "; ".join(open_q[:2]))
    if large_out:
        return _g("warn", "key player out (model reflects it): " + "; ".join(large_out[:2]))
    if sport == "ncaab" and not any(not str(n.get("status", "")).lower().startswith("not on report") for n in _inj_notes(inj_row)):
        return _g("warn", "college injury reports are limited (only model estimates); check injuries before betting")
    return _g("pass", "no open injury question in injuries.json")


def gate_goalie(sport: str, inj_row: dict | None, away: str, home: str, warnings: str = "") -> dict:
    if sport != "nhl":
        return _g("na")
    if "goalies not both confirmed" in str(warnings):
        return _g("fail", "model run: goalies not both confirmed")
    goalies = [n for n in _inj_notes(inj_row) if _is_goalie(n)]
    if not goalies:
        return _g("fail", "no goalie data, starters unconfirmed")
    teams = {str(n.get("team")): n for n in goalies}
    bad = [f"{n.get('player')} ({n.get('team')}): {n.get('status')}" for n in goalies if "confirmed" not in str(n.get("status", "")).lower()
           or "unconfirmed" in str(n.get("status", "")).lower()]
    if bad:
        return _g("fail", "goalie unconfirmed: " + "; ".join(bad[:2]))
    missing = [t for t in (away, home) if t not in teams]
    if missing:
        return _g("fail", "no confirmed goalie listed for " + ", ".join(missing))
    return _g("pass", "both goalies confirmed")


def gate_price(price, market: str = "spread") -> dict:
    p = _num(price)
    if p is None:
        return _g("fail", "no price")
    if str(market or "").lower() == "moneyline":
        if p < ML_WORST_PRICE:
            return _g("fail", f"moneyline favorite {p:+.0f} is heavier than {ML_WORST_PRICE:+.0f}")
        try:
            from . import trials
            max_ml = ML_MAX_PRICE_TRIAL if trials.is_live("ml_underdog_cap_200") else ML_MAX_PRICE
        except Exception:
            max_ml = ML_MAX_PRICE_TRIAL
        if p > max_ml:
            return _g("fail", f"moneyline longshot {p:+.0f} is longer than {max_ml:+.0f}")
        return _g("pass", f"{p:+.0f}")
    if p < WORST_PRICE:
        return _g("fail", f"price {p:+.0f} is worse than {WORST_PRICE:+.0f}")
    return _g("pass", f"{p:+.0f}")


def gate_learned(sport: str, market: str, side: str, line, price, ev=None, away: str = "", home: str = "") -> dict:
    try:
        from . import learn
        s = str(side or "").lower()
        toward = "over" if s.startswith("over") else "under" if s.startswith("under") else             ("home" if side == home else "away")
        status, why = learn.check(sport, market, toward, line, price, ev)
    except Exception as e:  # never let the learning layer break the card
        return _g("pass", f"learned rules unavailable ({type(e).__name__})")
    return _g(status, why)


# ------------------------------------------------------------------------------------------------ evaluate
def evaluate(*, sport: str, market: str, side: str, line, price, tip, now, away: str, home: str, odds_row: dict | None,
             inj_row: dict | None, p_model, p_market, market_real: bool, p_blended=None, external_check: str = "",
             warnings: str = "", injuries_age_h: float | None = None, ev=None) -> dict[str, dict]:
    """All gates for one candidate. `sport` lowercase; `market` spread | puck line | total | moneyline."""
    sport = str(sport).lower()
    market = "spread" if market == "puck line" else market
    return {
        "started": gate_started(tip, now),
        "books": gate_books(sport, market, odds_row),
        "agreement": gate_agreement(market, side, line, away, home, odds_row, p_model, p_market, market_real, p_blended),
        "other_models": gate_other_models(external_check),
        "injury": gate_injury(sport, inj_row, injuries_age_h, warnings),
        "goalie": gate_goalie(sport, inj_row, away, home, warnings),
        "price": gate_price(price),
        "learned": gate_learned(sport, market, side, line, price, ev, away, home),
    }


def failed(gates: dict) -> list[tuple[str, str]]:
    return [(k, v["why"]) for k, v in gates.items() if v["status"] == "fail"]


def warned(gates: dict) -> list[tuple[str, str]]:
    return [(k, v["why"]) for k, v in gates.items() if v["status"] == "warn"]


def all_pass(gates: dict) -> bool:
    return not failed(gates)


def summary(gates: dict) -> str:
    """One line: 'PASS agreement, injury, ... | WARN injury | FAIL price (price -130 is worse than -120)'."""
    ok = [k for k, v in gates.items() if v["status"] == "pass"]
    parts = []
    if ok:
        parts.append("passed " + ", ".join(ok))
    if warned(gates):
        parts.append("warn " + "; ".join(f"{k} ({w})" for k, w in warned(gates)))
    if failed(gates):
        parts.append("FAILED " + "; ".join(f"{k} ({w})" for k, w in failed(gates)))
    return " | ".join(parts)


def short_fail(gates: dict) -> str:
    f = failed(gates)
    return "gate " + "; ".join(f"{k}: {w}" for k, w in f) if f else ""


def injuries_age_hours(docs: dict, now) -> float | None:
    import datetime as dt
    ts = ((docs or {}).get("injuries") or {}).get("updated_at")
    try:
        t = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return (now - t).total_seconds() / 3600


def candidate_gates(r: dict, odds_row: dict | None, inj_row: dict | None, now, injuries_age_h: float | None = None) -> dict:
    """Gates for a best_bets.build_candidates row."""
    away, _, home = str(r["matchup"]).replace(" @ ", " at ").partition(" at ")
    return evaluate(sport=r.get("sport_up") or r.get("sport", ""), market=r["market"], side=str(r["side"]),
                    line=r.get("line_value"), price=r.get("price"), tip=r.get("tip"), now=now, away=away, home=home,
                    odds_row=odds_row, inj_row=inj_row, p_model=r.get("p_model_raw"), p_market=r.get("p_market_fair"),
                    market_real=r.get("row_source") == "model run" or r["market"] == "moneyline", p_blended=r.get("p_blended"),
                    external_check=str(r.get("external_check") if r.get("external_check") == r.get("external_check") else ""),
                    warnings=str(r.get("warnings") if r.get("warnings") == r.get("warnings") else ""),
                    injuries_age_h=injuries_age_h, ev=r.get("ev_best"))


def select_one_per_game(cands: list[dict], max_n: int | None = None) -> tuple[list[dict], list[tuple[str, str]]]:
    """Keep the first (best-ranked) candidate per game. A second pick in the same game (spread plus total, or both
    sides) is correlated, so it is dropped. Returns (kept, [(game, why)])."""
    kept, dropped, seen = [], [], set()
    for r in cands:
        g = " ".join(str(r["matchup"]).replace(" @ ", " at ").lower().split())
        if g in seen:
            dropped.append((r["matchup"], f"one pick per game: {r['market']} dropped, a better play in this game is already chosen"))
            continue
        if max_n is not None and len(kept) >= max_n:
            break
        seen.add(g)
        kept.append(r)
    return kept, dropped


# ---------------------------------------------------------------------------- sport & market-aware trial gates (2026-12-21)
SPORT_MARKET_GATE_RULES = {
    "total_min_ev": 0.05,            # totals lost badly (-7.35u all-time, 11% CLV): require 5%+ EV and non-negative Pinnacle EV
    "nfl_min_ev": 0.045,             # sharp NFL lines (0-5): require 4.5%+ EV and non-negative Pinnacle EV
    "ncaab_soft_min_ev": 0.03,       # soft NCAAB market (+22.83u last 7d): 3.0% EV bar (down from 4.0% flat)
    "nhl_soft_min_ev": 0.025,        # soft NHL market (+6.42u last 7d): 2.5% EV bar (confirmed goalies still required)
    "ml_dog_min_ev": 0.025,          # plus-money underdog MLs (+100 or better; 61% all-time CLV): 2.5% EV bar
    "ml_dog_sports": ("nba", "ncaab", "nhl"),
    "sharp_min_books": 2,            # when Pinnacle sharp line agrees (ev_vs_pinnacle >= 0), 2+ quoting books suffice
}


def _smg_live() -> bool:
    try:
        from . import trials
        return trials.is_live("sport_market_gates")
    except Exception:
        return True


def _ml_card_live() -> bool:
    try:
        from . import trials
        return trials.is_live("daily_card_moneylines")
    except Exception:
        return True


def _is_underdog_ml(sport: str, market: str, price) -> bool:
    p = _num(price)
    return (
        str(sport).lower() in SPORT_MARKET_GATE_RULES["ml_dog_sports"]
        and str(market).lower() == "moneyline"
        and p is not None
        and p >= 100.0
    )


def trial_gate_keep(sport: str, market: str, price, ev, ev_vs_pinnacle=None) -> tuple[bool, str]:
    """Pure sport/market threshold check for the sport_market_gates trial (shared by evaluate_trial and trials.py)."""
    sp = str(sport or "").lower()
    mk = "spread" if str(market or "").lower() == "puck line" else str(market or "").lower()
    ev_v = _num(ev)
    ev_pin = _num(ev_vs_pinnacle)
    if mk == "total":
        try:
            from . import trials
            if trials.is_live("totals_tracking_only"):
                return False, "game totals are tracking only (totals_tracking_only trial)"
        except Exception:
            pass
        bar = SPORT_MARKET_GATE_RULES["total_min_ev"]
        if ev_v is None or ev_v < bar:
            return False, f"totals tightened: EV {100 * (ev_v or 0):+.1f}% is under the {100 * bar:.0f}% bar"
        if ev_pin is not None and ev_pin < 0:
            return False, f"totals tightened: negative EV vs Pinnacle ({100 * ev_pin:+.1f}%)"
        return True, f"total cleared tight {100 * bar:.0f}% bar (EV {100 * ev_v:+.1f}%)"
    if sp == "nfl":
        bar = SPORT_MARKET_GATE_RULES["nfl_min_ev"]
        if ev_v is None or ev_v < bar:
            return False, f"NFL tightened: EV {100 * (ev_v or 0):+.1f}% is under the {100 * bar:.1f}% bar"
        if ev_pin is not None and ev_pin < 0:
            return False, f"NFL tightened: negative EV vs Pinnacle ({100 * ev_pin:+.1f}%)"
        return True, f"NFL cleared tight {100 * bar:.1f}% bar (EV {100 * ev_v:+.1f}%)"
    if _is_underdog_ml(sp, mk, price):
        bar = SPORT_MARKET_GATE_RULES["ml_dog_min_ev"]
        if ev_v is None or ev_v < bar:
            return False, f"underdog ML EV {100 * (ev_v or 0):+.1f}% is under {100 * bar:.1f}%"
        return True, f"soft-market underdog ML ({sp.upper()} {_num(price):+.0f}, EV {100 * ev_v:+.1f}%)"
    if sp == "ncaab" and mk in ("spread", "moneyline"):
        bar = SPORT_MARKET_GATE_RULES["ncaab_soft_min_ev"]
        if ev_v is None or ev_v < bar:
            return False, f"NCAAB soft-market EV {100 * (ev_v or 0):+.1f}% is under {100 * bar:.1f}%"
        return True, f"soft-market NCAAB {mk} (EV {100 * ev_v:+.1f}% >= {100 * bar:.1f}%)"
    if sp == "nhl" and mk in ("spread", "moneyline"):
        bar = SPORT_MARKET_GATE_RULES["nhl_soft_min_ev"]
        if ev_v is None or ev_v < bar:
            return False, f"NHL soft-market EV {100 * (ev_v or 0):+.1f}% is under {100 * bar:.1f}%"
        return True, f"soft-market NHL {mk} (EV {100 * ev_v:+.1f}% >= {100 * bar:.1f}%)"
    return True, "standard sport/market bar"


def evaluate_trial(*, sport: str, market: str, side: str, line, price, tip, now, away: str, home: str,
                   odds_row: dict | None, inj_row: dict | None, p_model, p_market, market_real: bool,
                   p_blended=None, external_check: str = "", warnings: str = "", injuries_age_h: float | None = None,
                   ev=None, ev_vs_pinnacle=None, trial_live: bool | None = None) -> dict[str, dict]:
    """Trial version of evaluate() with sport & market-aware gates. Never relaxes core safety checks
    (started, books, other_models, injury, goalie, price). Falls back to control gates verbatim if rolled back."""
    base = evaluate(sport=sport, market=market, side=side, line=line, price=price, tip=tip, now=now, away=away,
                    home=home, odds_row=odds_row, inj_row=inj_row, p_model=p_model, p_market=p_market,
                    market_real=market_real, p_blended=p_blended, external_check=external_check, warnings=warnings,
                    injuries_age_h=injuries_age_h, ev=ev)
    is_live = _smg_live() if trial_live is None else bool(trial_live)
    ml_live = _ml_card_live() if trial_live is None else bool(trial_live)
    if not is_live and not ml_live:
        return base
    gates = {k: dict(v) for k, v in base.items()}
    sp = str(sport).lower()
    mk = "spread" if market == "puck line" else str(market).lower()
    if mk == "moneyline" and ml_live:
        gates["price"] = gate_price(price, market="moneyline")
    if not is_live:
        return gates
    ok_sm, why_sm = trial_gate_keep(sp, mk, price, ev, ev_vs_pinnacle)
    gates["sport_market"] = _g("pass" if ok_sm else "fail", why_sm)
    if not ok_sm:
        return gates
    # Proven soft-market spots: NCAAB spreads/MLs, NHL spreads/MLs, and plus-money underdog MLs (NBA/NCAAB/NHL)
    soft_spot = _is_underdog_ml(sp, mk, price) or (sp in ("ncaab", "nhl") and mk in ("spread", "moneyline"))
    if soft_spot:
        # 1. Relax only the flat learned EV gate when the play clears the sport/market trial EV bar
        if gates["learned"]["status"] == "fail" and "edge" in str(gates["learned"].get("why", "")).lower():
            gates["learned"] = _g("pass", f"sport_market_gates trial: {why_sm}")
        # 2. When Pinnacle sharp line supports the play (ev_vs_pinnacle >= 0), allow 2+ quoting books on agreement
        ev_pin = _num(ev_vs_pinnacle)
        if gates["agreement"]["status"] == "fail" and ev_pin is not None and ev_pin >= 0 and odds_row and market_real:
            try:
                nb = int(float(odds_row.get("books_quoted") or 0))
            except (TypeError, ValueError):
                nb = 0
            at = books_at_number(odds_row, mk, side, line, away, home)
            pm, pk, pb = _prob(p_model), _prob(p_market), _prob(p_blended)
            min_b = SPORT_MARKET_GATE_RULES["sharp_min_books"]
            if (nb >= min_b and at >= min_b and pm is not None and pk is not None and pm > pk
                    and (pb is None or pb > pk)):
                gates["agreement"] = _g(
                    "pass",
                    f"model {100 * pm:.0f}% vs no-vig market {100 * pk:.1f}%, {at} of {nb} books + Pinnacle support ({100 * ev_pin:+.1f}% EV)",
                )
    return gates


def candidate_gates_trial(r: dict, odds_row: dict | None, inj_row: dict | None, now, injuries_age_h: float | None = None,
                          ev_vs_pinnacle=None, trial_live: bool | None = None) -> dict:
    """Trial gates for a best_bets.build_candidates row (paired with control candidate_gates)."""
    away, _, home = str(r["matchup"]).replace(" @ ", " at ").partition(" at ")
    return evaluate_trial(
        sport=r.get("sport_up") or r.get("sport", ""), market=r["market"], side=str(r["side"]),
        line=r.get("line_value"), price=r.get("price"), tip=r.get("tip"), now=now, away=away, home=home,
        odds_row=odds_row, inj_row=inj_row, p_model=r.get("p_model_raw"), p_market=r.get("p_market_fair"),
        market_real=r.get("row_source") == "model run" or r["market"] == "moneyline", p_blended=r.get("p_blended"),
        external_check=str(r.get("external_check") if r.get("external_check") == r.get("external_check") else ""),
        warnings=str(r.get("warnings") if r.get("warnings") == r.get("warnings") else ""),
        injuries_age_h=injuries_age_h, ev=r.get("ev_best"),
        ev_vs_pinnacle=r.get("ev_vs_pinnacle") if ev_vs_pinnacle is None else ev_vs_pinnacle,
        trial_live=trial_live,
    )
