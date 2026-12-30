"""Trial changes and the new-vs-old model head-to-head (added 2026-12-15).

Owner direction (2026-12-15): promising changes go LIVE as labeled trials even before they clear the strict
out-of-sample bar, as long as they are not clearly worse. The old behavior stays as a tracked control, every trial is
scored against it, and a trial that underperforms is rolled back automatically (history/trials_state.json).

results.json gets two optional keys (PICKS_FORMAT.md):
  trials        = {"model_version", "note", "items": [{"key","label","status","started","control","rule","evidence",
                   "control_rec": REC, "trial_rec": REC}]}
  model_compare = {"model_version", "since", "note", "control": BLOCK, "trial": BLOCK,
                   "features": {key: {"label", "control": REC, "trial": REC}}, "history": {"control": BLOCK, "trial": BLOCK}}
  BLOCK = {"label", "combined": REC, "by_sport": {SPORT: REC}}; REC as in scorecard.py (units/roi of the trial side use
  the trial's stake sizes, so roi = units won / units staked).
Plays compared: daily picks, bet alerts and locksAI flagged plays (graded). Control = old model: every play, flat 1 unit.
Trial = new model: the learned per-sport gates (e.g. the NCAAB 4% edge bar) applied where the play's edge was logged,
and edge-based sizing (sizing.py). The nightly settle (results.py -> results_feed.build_results) refreshes both blocks
and runs the rollback check.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import market_rules, scorecard, sizing

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "history" / "trials_state.json"
ALERTS_FILE = ROOT / "history" / "trial_alerts.json"
ALERT_KEEP_DAYS = 2


def _persist_alerts(new_alerts: list[dict], today_d: dt.date, write_state: bool = True) -> list[dict]:
    """Keep trial alerts durable for ALERT_KEEP_DAYS days so hourly runs cannot consume an alert before nightly sees it."""
    import os as _os
    if _os.environ.get("PYTEST_CURRENT_TEST") and ALERTS_FILE == ROOT / "history" / "trial_alerts.json":
        write_state = False
    st_now = load_state()
    saved: list[dict] = []
    try:
        if ALERTS_FILE.exists():
            raw = json.loads(ALERTS_FILE.read_text())
            if isinstance(raw, list):
                saved = [a for a in raw if isinstance(a, dict)]
    except Exception:
        saved = []
    merged: dict[tuple[str, str, str], dict] = {}
    for a in saved + list(new_alerts or []):
        at = str(a.get("at") or today_d.isoformat())
        try:
            age = (today_d - dt.date.fromisoformat(at[:10])).days
        except ValueError:
            age = 0
        # Drop stale rollback alerts when trials_state already recorded that rollback more than ALERT_KEEP_DAYS ago
        if a.get("kind") == "rollback":
            rec_at = str((st_now.get(str(a.get("key", ""))) or {}).get("at") or "")[:10]
            if rec_at:
                try:
                    if (today_d - dt.date.fromisoformat(rec_at)).days > ALERT_KEEP_DAYS:
                        continue
                except ValueError:
                    pass
        if 0 <= age <= ALERT_KEEP_DAYS:
            k = (str(a.get("key", "")), str(a.get("kind", "")), at[:10])
            merged[k] = dict(a, at=at[:10])
    out = sorted(merged.values(), key=lambda x: (x.get("at", ""), x.get("key", "")), reverse=True)
    if write_state and (new_alerts or len(out) != len(saved)):
        try:
            ALERTS_FILE.parent.mkdir(exist_ok=True)
            ALERTS_FILE.write_text(json.dumps(out, indent=1) + "\n")
        except OSError:
            pass
    return out
MODEL_VERSION = "locksAI 2026-12-15 (trial: edge sizing, learned per-sport gates, 2-4 leg parlay rules, market-behavior rules)"
SINCE = "2026-12-15"
LIVE_NOW_SINCE = "2026-12-29"   # learned checks removed; forward test of the live model starts here
FREEZE_UNTIL = "2026-12-29"   # owner-approved trial freeze (2026-12-15): no new model trials until this date, except prob_calibration
SOURCES = ("daily_pick", "bet_alert", "locksai_flag")
MIN_PLAYS = 50          # rollback is judged only after this many trial-era plays
ROLLBACK_ROI_GAP = 2.0  # percentage points of ROI the trial may trail the control before it is rolled back
ML_CARD_SINCE = "2026-12-29"
ML_CARD_MIN_PLAYS = 30
ML_CARD_ROI_GAP = 5.0
ML_CARD_MIN_ROI = -5.0

TRIALS = {
    "edge_sizing": {"label": "Bet size by edge (0.5u to 2u)", "control": "flat 1 unit on every play",
                    "rule": f"rolled back if, after {MIN_PLAYS}+ sized plays since {SINCE}, its ROI trails flat 1u by {ROLLBACK_ROI_GAP:g}+ points",
                    "evidence": "88 graded flagged plays Dec 3-14: flat -12.2% ROI, sized -10.3% (less loss, small sample)"},
    "learned_gates": {"label": "Pick checks learned for each sport (NCAAB needs a 4% edge)", "control": "every play at the old 2.5% bar",
                      "rule": f"rolled back by the weekly learning when the rule hurts walk-forward results; also here if after {MIN_PLAYS}+ plays the kept plays' ROI trails all plays by {ROLLBACK_ROI_GAP:g}+ points",
                      "evidence": "walk-forward Dec 3-14: would have saved about 12 units, mostly from one day (Dec 12)"},
    "parlay_rules": {"label": "Nightly parlay: 2-4 legs, one per game, only picks that passed every check", "control": "earlier 4 spreads + 4 totals card",
                     "rule": "rolled back to no parlay (singles only) if after 30 graded parlays it is down 25%+",
                     "evidence": "no graded history yet; fewer legs cut the house edge the bettor pays"},
    "sport_market_gates": {"label": "Pick checks for each sport and bet type (tight totals/NFL, soft-market NCAAB/NHL/underdog MLs)",
                           "control": "saved decisions of the old learned checks (4% NCAAB edge bar; includes moneylines)",
                           "rule": f"rolled back if, after {MIN_PLAYS}+ kept plays since {SINCE}, the return for the trial checks trails the previous checks by {ROLLBACK_ROI_GAP:g}+ points",
                           "evidence": "Dec 3-21 graded plays: NCAAB underdog MLs +19.5% ROI (68% CLV), NBA underdog MLs +52.2% ROI, NHL MLs 57% CLV, while NCAAB totals lost -44.4% ROI (15% CLV) and NFL went 0-5; owner-approved trial Dec 21, 2026"},
    "totals_tracking_only": {"label": "Game totals set to tracking only (excluded from daily card, parlay, and bet alerts)",
                             "started": ML_CARD_SINCE,
                             "control": "allow game totals on the daily card, parlay, and bet alerts",
                             "rule": f"rolled back if, after {ML_CARD_MIN_PLAYS}+ graded tracked game totals since {ML_CARD_SINCE}, their ROI is positive and beats non-total plays by {ROLLBACK_ROI_GAP:g}+ points",
                             "evidence": "Dec 3-29 flagged totals: 8-15 (-7.36u, -32.0% ROI, -0.59 pts CLV); tracked total unders -7.2% over 146; background tracking and NCAAB totals blend stay on"},
    "daily_card_moneylines": {"label": "Moneylines on the daily card (any sport, when they pass every check)",
                              "started": ML_CARD_SINCE,
                              "control": "spreads only on the daily card (game totals are tracking only)",
                              "rule": (f"rolled back automatically if, after {ML_CARD_MIN_PLAYS}+ graded moneyline daily picks since {ML_CARD_SINCE}, "
                                       f"their return is negative and trails the spreads daily card by {ML_CARD_ROI_GAP:g}+ points "
                                       f"(or is {ML_CARD_MIN_ROI:g}% or worse while beating the close under 50% of the time)"),
                              "evidence": "Dec 15-29 graded flagged moneylines: +14.07u over 71 plays (+19.8% ROI, 58% CLV); all-time Dec 3-29: +12.44u over 112 plays (+11.1% ROI, 61% CLV); owner-approved live trial Dec 29, 2026"},
    "ml_underdog_cap_200": {"label": "Cap daily-card moneyline underdogs at +200 (keep -500 favorite floor)",
                            "started": ML_CARD_SINCE,
                            "control": "graded tracked +201..+300 moneyline plays (the excluded underdog band)",
                            "rule": f"rolled back if, after {ML_CARD_MIN_PLAYS}+ graded +201..+300 moneyline plays since {ML_CARD_SINCE}, their ROI beats -500..+200 plays by {ROLLBACK_ROI_GAP:g}+ points",
                            "evidence": "Live Dec 3-29: -500..+200 went 36-36-1 (+15.34u, +21.0% ROI, +1.80% CLV) vs +201..+300 10-29 (-2.90u, -7.4% ROI, -0.09% CLV); 2026-27 OOS backtest: +100..+200 +1.0% vs +201..+300 -22.2%"},
    "large_spread_split_relax": {"label": "Allow 1.5-pt book range on large spreads (20+ point spreads)",
                                 "started": ML_CARD_SINCE,
                                 "control": "strict-limit large spreads (20+ pt spreads within the 1.0-pt book-split limit)",
                                 "rule": f"rolled back if, after {ML_CARD_MIN_PLAYS}+ graded relaxed large-spread plays since {ML_CARD_SINCE}, their ROI trails strict-limit large spreads by {ROLLBACK_ROI_GAP:g}+ points",
                                 "evidence": "Dec 3-29 flagged spreads 20+ pt spreads with 1.0..1.5 book range went 10-5 (+4.44u, +29.6% ROI); 60.1% of NCAAB 20+ pt spreads snapshots have at least 1.0 range vs 11.9% at least 1.5"},
    "sharp_signal": {"label": "Sharp vs public split shown on picks", "control": "not shown",
                     "rule": "information only; becomes a confidence input only if a walk-forward test shows it helps",
                     "evidence": "300 graded move signals: following sharp-money moves won 39% (clearly worse), so it is not used to pick"},
}


# Market-behavior rules from the "why books set lines this way" study (market_rules.py, market_theory_backtest.py).
# Each is its own trial so it can be rolled back alone. caution = bet size halved + warning; support = note only.
for _k, _m in market_rules.DEFAULTS.items():
    TRIALS["mr_" + _k] = {
        "label": _m["label"],
        "control": "no note and full size" if _m["effect"] == "caution" else "plays without this note",
        "rule": (f"rolled back if, after {market_rules.MIN_PLAYS_ROLLBACK}+ flagged plays since {SINCE}, "
                 + ("the flagged plays out-earn the rest by " if _m["effect"] == "caution" else "the flagged plays trail the rest by ")
                 + f"{market_rules.ROLLBACK_ROI_GAP:g}+ ROI points"),
        "evidence": "from our market study of graded plays"}


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def is_live(key: str) -> bool:
    return load_state().get(key, {}).get("status", "trial") != "rolled back"


def _rows() -> list[dict]:
    rows = [r for r in scorecard.load_rows() if r["source"] in SOURCES]
    try:
        from . import learn
    except Exception:
        learn = None
    try:                                   # which market rules apply to each graded play (market_rules.py)
        for r, h in zip(rows, market_rules.row_hits(rows)):
            r["mr_hits"] = h
    except Exception:
        for r in rows:
            r["mr_hits"] = set()
    for r in rows:
        r["ev"] = None
        if r.get("stake") is not None:
            r["ev"] = True
        if r.get("trial_frozen_at") and r.get("trial_keep") is not None:
            keep = bool(int(r["trial_keep"]))
        else:
            keep = True
            if learn is not None and r.get("ev_value") is not None:
                try:
                    st, _ = learn.check(str(r["sport"]).lower(), r.get("market"), r.get("toward"), r.get("line"), r.get("price"), r["ev_value"])
                    keep = st != "fail"
                except Exception:
                    keep = True
        r["trial_keep"] = keep
        if r.get("trial_frozen_at") and r.get("smg_keep") is not None:
            smg_ok = bool(int(r["smg_keep"]))
        else:
            smg_ok = True
            try:
                from . import pick_gates
                if r.get("ev_value") is not None:
                    smg_ok, _ = pick_gates.trial_gate_keep(r.get("sport"), r.get("market"), r.get("price"), r.get("ev_value"))
                else:
                    mk_l = str(r.get("market") or "").lower()
                    sp_l = str(r.get("sport") or "").lower()
                    smg_ok = (mk_l != "total") and (sp_l != "nfl")
            except Exception:
                smg_ok = keep
        r["smg_keep"] = smg_ok
    return rows


def _rec_units(rows: list[dict], sized: bool) -> dict:
    out = scorecard._rec(rows)
    if sized:
        staked = sum((r["stake"] if r.get("stake") is not None else 1.0) for r in rows)
        won = sum(float(r["units"] or 0) * (r["stake"] if r.get("stake") is not None else 1.0) for r in rows)
        out["units"] = scorecard._sign(won)
        out["roi"] = scorecard._sign(100 * won / staked, True) if staked else ""
        out["units_sized"], out["staked_sized"] = out["units"], f"{staked:.2f}"
    return out


def _block(label: str, rows: list[dict], sized: bool) -> dict:
    sports = sorted({str(r["sport"] or "").upper() for r in rows} - {""})
    return {"label": label, "combined": _rec_units(rows, sized),
            "by_sport": {s: _rec_units([r for r in rows if str(r["sport"] or "").upper() == s], sized) for s in sports}}


def _roi(rec: dict) -> float | None:
    try:
        return float(str(rec["roi"]).rstrip("%"))
    except (KeyError, ValueError):
        return None


def _graduation_check(item: dict) -> tuple[bool, str]:
    """Non-automatic graduation check for live trials. Never promotes automatically."""
    if item.get("status") != "trial":
        return False, ""
    lt = item.get("live_test")
    if isinstance(lt, dict) and lt.get("games"):
        games = int(lt.get("games") or 0)
        key = str(item.get("key") or "")
        min_g = 200 if key.startswith("nhl") else (60 if key.startswith("nfl") else 150)
        if games < min_g:
            return False, f"building sample ({games}/{min_g} games)"
        ll_t, ll_c = lt.get("logloss_trial"), lt.get("logloss_control")
        if ll_t is not None and ll_c is not None:
            if float(ll_t) < float(ll_c):
                return True, f"ready for manual review: log loss {ll_t} below control {ll_c} over {games} games"
            return False, f"not ahead of control (log loss {ll_t} vs {ll_c})"
        mae_t, mae_c = lt.get("mae_trial"), lt.get("mae_control")
        if mae_t is not None and mae_c is not None:
            if float(mae_t) < float(mae_c):
                return True, f"ready for manual review: MAE {mae_t} below control {mae_c} over {games} games"
            return False, f"not ahead of control (MAE {mae_t} vs {mae_c})"
    trec = item.get("trial_rec")
    crec = item.get("control_rec")
    if isinstance(trec, dict):
        plays = int(trec.get("plays") or 0)
        if plays < 100:
            return False, f"building sample ({plays}/100 plays)"
        t_roi = _roi(trec)
        c_roi = _roi(crec) if isinstance(crec, dict) else None
        ev_pct = trec.get("avg_clv_ev_pct")
        if t_roi is not None and t_roi > 0 and (c_roi is None or t_roi >= c_roi) and (ev_pct is None or float(ev_pct) > -2.0):
            return True, f"ready for manual review: {trec.get('roi')} ROI over {plays} plays"
        return False, "has not cleared graduation bar (100+ plays, positive ROI at least control, healthy CLV)"
    return False, ""


def _is_large_spread_relaxed(r: dict) -> bool:
    """True when a 20+ pt spread was added by the large_spread_split_relax trial (book range in [CONFLICT, SPLIT_SPREAD))."""
    if "large_spread_relaxed" in str(r.get("note") or ""):
        return True
    raw_tags = r.get("tags")
    if raw_tags:
        try:
            td = json.loads(raw_tags) if isinstance(raw_tags, str) else (raw_tags if isinstance(raw_tags, dict) else {})
            if isinstance(td, dict):
                if td.get("large_spread_relaxed"):
                    return True
                br = td.get("book_range") if td.get("book_range") is not None else td.get("spread_range")
                if br is not None:
                    from .source_merge import CONFLICT, SPLIT_SPREAD
                    sp = str(r.get("sport") or "").lower()
                    return CONFLICT.get(sp, 1.0) <= float(br) < SPLIT_SPREAD.get(sp, 1.5)
        except (ValueError, TypeError):
            pass
    return False


def build(today: dt.date | None = None, write_state: bool = True) -> tuple[dict, dict]:
    rows = _rows()
    new = [r for r in rows if str(r["date"]) >= SINCE]
    old = [r for r in rows if str(r["date"]) < SINCE]

    def pair(rs, use_rules=False):
        return (_block("Old model (control): every play, flat 1 unit", rs, False),
                _block("Original Dec 15 trial recipe, as recorded: learned checks + bet size by edge (both since rolled back)", [(market_rules.trim_row(r) if use_rules else r) for r in rs if r["trial_keep"]], True))

    c_new, t_new = pair(new, True)       # the live test includes the market rules; the replay (history) stays as first published
    c_old, t_old = pair(old)
    feats = {
        "edge_sizing": {"label": TRIALS["edge_sizing"]["label"], "control": _rec_units(new, False), "trial": _rec_units(new, True)},
        "learned_gates": {"label": TRIALS["learned_gates"]["label"], "control": _rec_units(new, False),
                          "trial": _rec_units([r for r in new if r["trial_keep"]], False)},
        "sport_market_gates": {"label": TRIALS["sport_market_gates"]["label"],
                               "control": _rec_units([r for r in new if r["trial_keep"]], False),
                               "trial": _rec_units([r for r in new if r["smg_keep"]], False)},
        "totals_tracking_only": {
            "label": TRIALS["totals_tracking_only"]["label"],
            "control": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                   and str(r.get("market") or "").lower() == "total"], False),
            "trial": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                 and str(r.get("market") or "").lower() != "total"], False),
        },
        "daily_card_moneylines": {
            "label": TRIALS["daily_card_moneylines"]["label"],
            "control": _rec_units([r for r in rows if r["source"] == "daily_pick" and str(r["date"]) >= ML_CARD_SINCE
                                   and str(r.get("market") or "").lower() in ("spread", "puck line", "puckline", "run line")], False),
            "trial": _rec_units([r for r in rows if r["source"] == "daily_pick" and str(r["date"]) >= ML_CARD_SINCE
                                 and str(r.get("market") or "").lower() == "moneyline"], False),
        },
        "ml_underdog_cap_200": {
            "label": TRIALS["ml_underdog_cap_200"]["label"],
            "control": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                   and str(r.get("market") or "").lower() == "moneyline"
                                   and r.get("price") is not None and 200.0 < float(r["price"]) <= 300.0], False),
            "trial": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                 and str(r.get("market") or "").lower() == "moneyline"
                                 and r.get("price") is not None and -500.0 <= float(r["price"]) <= 200.0], False),
        },
        "large_spread_split_relax": {
            "label": TRIALS["large_spread_split_relax"]["label"],
            "control": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                   and str(r.get("market") or "").lower() in ("spread", "puck line")
                                   and r.get("line") is not None and abs(float(r["line"])) >= 20.0
                                   and not _is_large_spread_relaxed(r)], False),
            "trial": _rec_units([r for r in rows if str(r["date"]) >= ML_CARD_SINCE
                                 and str(r.get("market") or "").lower() in ("spread", "puck line")
                                 and r.get("line") is not None and abs(float(r["line"])) >= 20.0
                                 and _is_large_spread_relaxed(r)], False),
        },
    }
    try:
        feats.update(market_rules.trial_features(new, _rec_units))
    except Exception as ex:
        print("market rules scoring skipped:", repr(ex)[:120])
    today_d = today or dt.date.today()
    state = load_state()
    items = []
    alerts: list[dict] = []
    for key, t in TRIALS.items():
        st = state.get(key, {}).get("status") or ("info only" if key == "sharp_signal" else "trial")
        f = feats.get(key)
        if key.startswith("mr_") and f and st == "trial" and f.get("rollback"):
            st = "rolled back"
            why = f.get("why", "")
            state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
            alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                           "message": f"Trial rolled back ({t['label']}): {why}"})
        elif key == "daily_card_moneylines" and f and st == "trial" and f["trial"]["plays"] >= ML_CARD_MIN_PLAYS:
            a, b = _roi(f["trial"]), _roi(f["control"])
            clv_raw = str(f["trial"].get("clv_pct") or "").rstrip("%")
            try:
                clv_v = float(clv_raw) if clv_raw else None
            except ValueError:
                clv_v = None
            trails_ctrl = (b is not None and f["control"]["plays"] >= 15 and a is not None and a < 0.0 and a < b - ML_CARD_ROI_GAP)
            bad_standalone = (a is not None and a <= ML_CARD_MIN_ROI and (clv_v is None or clv_v < 50.0))
            if trails_ctrl or bad_standalone:
                st = "rolled back"
                why = (f"moneyline daily picks ROI {a:+.1f}% vs spreads control {b:+.1f}% over {f['trial']['plays']} plays"
                       if trails_ctrl else
                       f"moneyline daily picks ROI {a:+.1f}% over {f['trial']['plays']} plays"
                       + (f" (beat close {clv_v:.0f}%)" if clv_v is not None else ""))
                state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
                alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                               "message": f"Trial rolled back ({t['label']}): {why}"})
        elif key == "ml_underdog_cap_200" and f and st == "trial" and f["control"]["plays"] >= ML_CARD_MIN_PLAYS:
            a, b = _roi(f["trial"]), _roi(f["control"])
            if a is not None and b is not None and b >= a + ROLLBACK_ROI_GAP:
                st = "rolled back"
                why = f"+201..+300 moneylines ROI {b:+.1f}% beat -500..+200 ROI {a:+.1f}% over {f['control']['plays']} +201..+300 plays"
                state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
                alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                               "message": f"Trial rolled back ({t['label']}): {why}"})
        elif key == "totals_tracking_only" and f and st == "trial" and f["control"]["plays"] >= ML_CARD_MIN_PLAYS:
            a, b = _roi(f["trial"]), _roi(f["control"])
            if a is not None and b is not None and b > 0 and b >= a + ROLLBACK_ROI_GAP:
                st = "rolled back"
                why = f"tracked game totals ROI {b:+.1f}% beat non-totals {a:+.1f}% over {f['control']['plays']} totals plays"
                state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
                alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                               "message": f"Trial rolled back ({t['label']}): {why}"})
        elif key == "large_spread_split_relax" and f and st == "trial" and f["trial"]["plays"] >= ML_CARD_MIN_PLAYS:
            a, b = _roi(f["trial"]), _roi(f["control"])
            if a is not None and b is not None and a < b - ROLLBACK_ROI_GAP:
                st = "rolled back"
                why = f"relaxed large spreads ROI {a:+.1f}% vs strict-limit large spreads {b:+.1f}% over {f['trial']['plays']} plays"
                state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
                alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                               "message": f"Trial rolled back ({t['label']}): {why}"})
        elif f and st == "trial" and not key.startswith("mr_") and key not in ("daily_card_moneylines", "ml_underdog_cap_200", "totals_tracking_only", "large_spread_split_relax") and f["trial"]["plays"] >= MIN_PLAYS:
            a, b = _roi(f["trial"]), _roi(f["control"])
            if a is not None and b is not None and a < b - ROLLBACK_ROI_GAP:
                st = "rolled back"
                why = f"trial ROI {a:+.1f}% vs control {b:+.1f}% over {f['trial']['plays']} plays"
                state[key] = {"status": st, "at": today_d.isoformat(), "why": why}
                alerts.append({"key": key, "kind": "rollback", "label": t["label"], "at": today_d.isoformat(),
                               "message": f"Trial rolled back ({t['label']}): {why}"})
        items.append({"key": key, "label": t["label"], "status": st, "started": t.get("started", SINCE), "control": t["control"],
                      "rule": t["rule"], "evidence": t["evidence"],
                      "control_rec": f["control"] if f else None, "trial_rec": f["trial"] if f else None})
    if write_state:
        try:
            STATE.parent.mkdir(exist_ok=True)
            STATE.write_text(json.dumps(state, indent=1) + "\n")
        except OSError:
            pass
    try:   # 2026-12-22 shadow-only trials (tracking only, never change picks or bet size): shadow_trials.py
        from . import shadow_trials
        items.extend(shadow_trials.items())
    except Exception as ex:
        print("shadow trials skipped:", repr(ex)[:120])
    try:   # 2026-12-15 model upgrade trials (player ratings, book signals, line-move timing, NCAAB tiers): model_trials.py
        from . import model_trials
        items.extend(model_trials.items(today, write_state=write_state))
        try:   # 2026-12-29 NCAAB lighter blend (tracking only)
            items.append(model_trials.light_blend_item())
        except Exception as e:
            print("light blend trial item skipped:", repr(e)[:120])
        try:   # 2026-12-22 NCAAB totals blend trial (KenPom AdjO/AdjD/AdjT + BartTorvik + Haslametrics) vs old total
            items.append(model_trials.totals_item(write_state=write_state))
        except Exception as e:
            print("totals trial item skipped:", repr(e)[:120])
    except Exception:
        pass
    try:   # 2026-12-22 outdoor weather totals trial (NFL + NCAAF, Open-Meteo) vs pre-weather control
        from . import model_trials
        items.append(model_trials.weather_totals_item(write_state=write_state))
    except Exception as e:
        print("weather totals trial item skipped:", repr(e)[:120])
    try:   # 2026-12-22 BartTorvik player-level NCAAB injuries trial vs previous injury adjustment
        from . import model_trials
        items.append(model_trials.btv_injuries_item(write_state=write_state))
        items.append(model_trials.btv_injuries_light_item())
    except Exception as e:
        print("BartTorvik injury trial item skipped:", repr(e)[:120])
    try:   # 2026-12-29 NBA rest, altitude, and official referee assignments (tracking-only shadow trials)
        from . import nba_context_trials
        items.extend(nba_context_trials.items())
    except Exception as e:
        print("NBA context shadow trials skipped:", repr(e)[:120])
    for it in items:
        ready, gnote = _graduation_check(it)
        it["ready_to_graduate"] = ready
        if gnote:
            it["graduation_note"] = gnote
        ra = it.get("review_alert")
        if isinstance(ra, dict) and ra.get("is_new"):
            alerts.append({"key": it["key"], "kind": ra.get("kind", "review"), "label": it["label"],
                           "at": ra.get("flagged_at", today_d.isoformat()), "message": ra.get("message", "")})
    note = "Trial changes are live but unproven. Each is scored against the old behavior and rolled back automatically if it does worse."
    freeze = None
    if today_d.isoformat() < FREEZE_UNTIL:
        freeze = {"until": FREEZE_UNTIL, "note": ("Trial freeze: no new model trials are added until Dec 29, 2026 so the ~20 running trials can build a record. "
                                                  "The one exception is the probability calibration check.")}
        note += " " + freeze["note"]
    trials = {"model_version": MODEL_VERSION,
              "note": note,
              "items": [{k: v for k, v in i.items() if v is not None} for i in items]}
    alerts = _persist_alerts(alerts, today_d, write_state=write_state)
    if alerts:
        trials["alerts"] = alerts
    if freeze:
        trials["freeze"] = freeze
    # Forward-looking comparison of the model that is live now (added 2026-12-29). The headline trial above keeps
    # scoring the Dec 15 recipe (learned checks + bet size by edge) exactly as each play was recorded, so its history
    # stays honest after those two features were rolled back. This block instead scores plays from LIVE_NOW_SINCE on
    # the way the live model treats them today: sport/market checks, flat 1 unit, caution rules halve the stake.
    live_rows = [r for r in rows if str(r["date"]) >= LIVE_NOW_SINCE]

    def _live_stake(r):
        base = dict(r, stake=1.0)
        try:
            return market_rules.trim_row(base)
        except Exception:
            return base

    live_kept = [_live_stake(r) for r in live_rows if r["smg_keep"]]
    live_now = {
        "since": LIVE_NOW_SINCE,
        "note": ("Forward test of the model as it runs today, on plays recorded since " + LIVE_NOW_SINCE + ": "
                 "the control takes every play at a flat 1 unit; the live model applies the sport and bet-type checks, "
                 "a flat 1 unit, and halves the stake on caution rules. The learned checks and bet size by edge are "
                 "rolled back and are not part of it. The headline comparison above keeps the original Dec 15 recipe "
                 "as each play was recorded, so earlier history is unchanged."),
        "control": _block("Every play, flat 1 unit", live_rows, False),
        "live": _block("Live model today: sport and bet-type checks, flat 1 unit, caution rules halve the stake", live_kept, True),
    }
    compare = {"model_version": MODEL_VERSION, "since": SINCE, "primary": "live_now", "primary_since": LIVE_NOW_SINCE,
               "history_dec15": {"since": SINCE, "note": "Original Dec 15 trial recipe (learned checks + bet size by edge, both since rolled back); kept as history.", "control": c_new, "trial": t_new},
               "note": ("Same graded plays, two ways: the old model (every play, flat 1 unit) vs the original Dec 15 trial recipe "
                        "(learned checks, bet size by edge), scored as each play was recorded. Both parts of that recipe were "
                        "later rolled back, so see the separate current-model comparison (live_now, primary) for the model running today. "
                        "'since' is when the new model went live; 'history' replays both on "
                        "earlier plays, but the learned checks were fit on those same plays, so 'history' flatters the new model; "
                        "only the live numbers since that date are a fair test. Small samples: expect noise for weeks."),
               "control": c_new, "trial": t_new, "live_now": live_now, "features": {k: {kk: vv for kk, vv in v.items() if kk in ("label", "control", "trial")} for k, v in feats.items()}, "history": {"control": c_old, "trial": t_old}}
    return trials, compare
