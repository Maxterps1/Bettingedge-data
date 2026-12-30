"""Self-learning from our own graded plays (walk-forward only, CLV-led, guarded, with rollback).

Every settled row in history/tracking.sqlite (daily picks, flagged paper bets, opening-value signals, totals leans, bet
alerts) is turned into PRE-BET features only (sport, market, side type, price, line size, model EV, confidence). Candidate
targeting rules are learned on earlier days and scored on later days they never saw (walk-forward by day). A rule is
adopted only when ALL of these hold on the out-of-sample days:
  * kept plays beat the baseline (all plays) by >= MIN_GAIN_U units AND by ROI,
  * the gain shows up in both halves of the test days,
  * a day-block bootstrap puts P(gain > 0) >= MIN_BOOT,
  * at least MIN_KEPT plays are kept and at least MIN_BLOCKED are blocked (so it is not one lucky game).
Several rules are tried each week, so the bar is deliberately strict (multiple-comparison guard).

Adopted rules go to history/learned_rules.json, which pick_gates.gate_learned() reads: an ADOPTED rule fails the gate
(play skipped); a PROBATION rule (passes everything but the bootstrap, which must still be >= PROBATION_BOOT) only warns
(the play may show, with the reason, at Low confidence; the unattended backup skips Low spreads). Never a probability change. All plays keep being
tracked, blocked or not, so the rules can be re-checked (shadow tracking). ROLLBACK: an adopted rule that, after it was
adopted, blocked plays that beat the plays it kept (>= ROLLBACK_MIN_N blocked plays since adoption, blocked ROI > kept ROI
and blocked ROI > 0) is removed. Every decision is appended to history/learn_log.jsonl.
Never runs git; never changes calibration.json.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT

RULES_FILE = ROOT / "history" / "learned_rules.json"
LOG_FILE = ROOT / "history" / "learn_log.jsonl"
TRACKING = ROOT / "history" / "tracking.sqlite"
BETS = ROOT / "bets" / "bets.sqlite"
PLAY_SOURCES = ("daily_pick", "locksai_flag", "opening_value", "totals_lean", "bet_alert")
# tracking-only leans that also learn a per-sport minimum model gap (tags.gap: + = model on the Under side)
LEAN_SOURCES = ("totals_lean", "props_under_lean", "totals_spotlight_lean", "props_spotlight_lean")
LEAN_SPORTS = ("nba", "nhl", "ncaab", "nfl", "ncaaf")
LEAN_MIN_ROWS = 20
MIN_TRAIN_DAYS = 2
MIN_GAIN_U = 3.0
MIN_BOOT = 0.90
MIN_KEPT = 25
MIN_BLOCKED = 20
ROLLBACK_MIN_N = 15
SEG_MIN_N = 12         # a segment needs this many training plays before it can be blocked
SEG_MAX_ROI = -0.15    # ... and training ROI at or below this
EV_GRID = (0.0, 0.03, 0.04, 0.05)
MAX_RULES = 6          # guardrail: never more than this many adopted segment blocks
# PROBATION (warn only, never a block): out-of-sample gain >= MIN_GAIN_U, kept ROI above baseline, gain in both halves and
# bootstrap P(gain>0) >= PROBATION_BOOT. The play can still be shown, with the reason, at Low confidence.
PROBATION_BOOT = 0.65


# ----------------------------------------------------------------------------------------------- features
def side_type(market: str, toward: str, line, price) -> str:
    m = str(market or "").replace("puck line", "spread")
    t = str(toward or "").lower()
    if m == "total":
        return "over" if t == "over" else "under"
    if m == "moneyline":
        try:
            return "ml_dog" if float(price) > 0 else "ml_fav"
        except (TypeError, ValueError):
            return "ml_unknown"
    try:
        return "spread_fav" if float(line) < 0 else "spread_dog"
    except (TypeError, ValueError):
        return "spread_unknown"


def segment(sport: str, market: str, toward: str, line, price) -> str:
    return f"{str(sport).lower()}|{side_type(market, toward, line, price)}"


def load_plays(tracking: Path = TRACKING, bets: Path = BETS, sources: tuple = PLAY_SOURCES) -> pd.DataFrame:
    con = sqlite3.connect(tracking)
    t = pd.read_sql("SELECT * FROM tracked", con)
    con.close()
    t = t[t.source.isin(sources) & t.result.isin(["W", "L", "P"])].copy()
    def _gap(s):
        try:
            v = json.loads(s or "{}").get("gap")
            return float(v) if v is not None else np.nan
        except (ValueError, TypeError, AttributeError):
            return np.nan
    t["lean_gap"] = t.tags.map(_gap) if len(t) else np.nan
    t["model_ev"], t["conf"] = np.nan, ""
    if Path(bets).exists() and len(t):
        bc = sqlite3.connect(bets)
        b = pd.read_sql("SELECT id, model_ev, note FROM bets", bc)
        bc.close()
        bid = pd.to_numeric(t.note.astype(str).str.extract(r"paper bet id (\d+)")[0], errors="coerce")
        bm = b.set_index("id")
        t["model_ev"] = bid.map(bm.model_ev)
        t["conf"] = bid.map(bm.note.astype(str).str.split(";").str[0].str.strip()).fillna("")
    t["seg"] = [segment(*a) for a in zip(t.sport, t.market, t.toward, t.line, t.price)]
    t["units"] = pd.to_numeric(t.units, errors="coerce").fillna(0.0)
    from .clv import row_clv_ev_pct
    t["clv_ev_pct"] = [row_clv_ev_pct(r) for r in t.to_dict("records")]
    return t.sort_values(["date", "key"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- rules
# each rule: fit(train) -> params ; keep(test, params) -> bool mask (True = play allowed)
CLV_PCT_PROTECT = 0.0   # unified EV % vs no-vig close (>0% beats both the close and the vig; unchanged -110 is -4.55%)


def _mean_clv_pct(df: pd.DataFrame) -> float:
    if "clv_ev_pct" in df.columns:
        s = pd.to_numeric(df["clv_ev_pct"], errors="coerce")
        if s.notna().any():
            return float(s.mean())
    from .clv import row_clv_ev_pct
    vals = [row_clv_ev_pct(r) for r in df.to_dict("records")]
    vals = [v for v in vals if v is not None]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _fit_segments(train: pd.DataFrame) -> dict:
    bad = []
    for seg, x in train.groupby("seg"):
        n = len(x)
        if n < SEG_MIN_N:
            continue
        roi = x.units.sum() / n
        clv_p = _mean_clv_pct(x)
        if roi <= SEG_MAX_ROI and not (clv_p == clv_p and clv_p > CLV_PCT_PROTECT):  # losing and NOT +EV vs no-vig close
            bad.append(seg)
    return {"blocked_segments": sorted(bad)}


def _keep_segments(test: pd.DataFrame, p: dict) -> pd.Series:
    return ~test.seg.isin(p.get("blocked_segments", []))


def _fit_ev(train: pd.DataFrame) -> dict:
    f = train[train.source == "locksai_flag"]
    best, best_u = 0.0, f.units.sum()
    for thr in EV_GRID:
        u = f[f.model_ev.fillna(1) >= thr].units.sum()
        if u > best_u + 1e-9:
            best, best_u = thr, u
    return {"flag_min_ev": best}


def _keep_ev(test: pd.DataFrame, p: dict) -> pd.Series:
    thr = p.get("flag_min_ev", 0.0)
    return ~((test.source == "locksai_flag") & (test.model_ev.fillna(1) < thr))


def _fit_sources(train: pd.DataFrame) -> dict:
    bad = []
    for src, x in train.groupby("source"):
        clv_p = _mean_clv_pct(x)
        if len(x) >= 20 and x.units.sum() / len(x) <= -0.08 and not (clv_p == clv_p and clv_p > CLV_PCT_PROTECT):
            bad.append(src)
    return {"blocked_sources": sorted(bad)}


def _keep_sources(test: pd.DataFrame, p: dict) -> pd.Series:
    return ~test.source.isin(p.get("blocked_sources", []))


def _fit_conf(train: pd.DataFrame) -> dict:
    f = train[train.source == "locksai_flag"]
    low = f[f.conf == "low"]
    return {"block_low_conf_flags": bool(len(low) >= 15 and low.units.sum() / len(low) <= -0.08)}


def _keep_conf(test: pd.DataFrame, p: dict) -> pd.Series:
    if not p.get("block_low_conf_flags"):
        return pd.Series(True, index=test.index)
    return ~((test.source == "locksai_flag") & (test.conf == "low"))


SCOPES = ("all", "nba", "nhl", "ncaab")        # each sport learns separately (plus one pooled scope)
PER_SPORT_RULES = ("flag_min_ev", "source_blocks", "low_conf_flags")   # segment blocks already carry the sport
NICE = {"lean_min_gap": "require a minimum model gap for the Under lean",
        "segment_blocks": "skip bet types that keep losing", "flag_min_ev": "require a bigger model edge",
        "source_blocks": "drop a losing pick source", "low_conf_flags": "skip low-confidence flagged plays"}


def base_name(rule: str) -> tuple[str, str]:
    """'flag_min_ev@nba' -> ('flag_min_ev', 'nba'); 'lean_min_gap:totals_lean@nhl' -> ('lean_min_gap', 'nhl')."""
    name, _, scope = str(rule).partition("@")
    return name.split(":")[0], scope or "all"


def lean_source(rule: str) -> str | None:
    name = str(rule).partition("@")[0]
    return name.split(":", 1)[1] if ":" in name else None


def scoped(plays: pd.DataFrame, scope: str) -> pd.DataFrame:
    return plays if scope == "all" else plays[plays.sport.astype(str).str.lower() == scope]


def nice(rule: str, params: dict | None = None) -> str:
    name, scope = base_name(rule)
    txt = NICE.get(name, name.replace("_", " "))
    p = params or {}
    if name == "flag_min_ev" and p.get("flag_min_ev") is not None:
        txt = f"require at least a {100 * float(p['flag_min_ev']):.0f}% model edge"
    if name == "segment_blocks" and p.get("blocked_segments"):
        txt += " (" + ", ".join(s.replace("|", " ").replace("_", " ").upper().replace(" SPREAD", " spread")
                                 .replace(" ML", " moneyline").replace(" FAV", " favorites").replace(" DOG", " underdogs")
                                 .replace(" OVER", " overs").replace(" UNDER", " unders") for s in p["blocked_segments"]) + ")"
    return txt + ("" if scope == "all" else f" in {scope.upper()}")


def _fit_lean_gap(train: pd.DataFrame) -> dict:
    g = train.lean_gap.dropna()
    if len(g) < LEAN_MIN_ROWS:
        return {"min_gap": None}
    best, best_u = None, train.units.sum()
    for thr in sorted({round(float(q), 2) for q in g.quantile([0.25, 0.5, 0.75])}):
        kept = train[train.lean_gap >= thr]
        if len(kept) >= 15 and kept.units.sum() > best_u + 1e-9:
            best, best_u = thr, kept.units.sum()
    return {"min_gap": best}


def _keep_lean_gap(test: pd.DataFrame, p: dict) -> pd.Series:
    thr = p.get("min_gap")
    if thr is None:
        return pd.Series(True, index=test.index)
    return ~(test.lean_gap.notna() & (test.lean_gap < thr))


RULES = {
    "segment_blocks": (_fit_segments, _keep_segments),
    "flag_min_ev": (_fit_ev, _keep_ev),
    "source_blocks": (_fit_sources, _keep_sources),
    "low_conf_flags": (_fit_conf, _keep_conf),
    "lean_min_gap": (_fit_lean_gap, _keep_lean_gap),      # only run per lean source and sport, never pooled
}


# ----------------------------------------------------------------------------------------------- walk-forward
def walk_forward(plays: pd.DataFrame, rule: str, min_train_days: int = MIN_TRAIN_DAYS) -> dict:
    fit, keep = RULES[rule]
    days = sorted(plays.date.unique())
    folds = []
    for i in range(min_train_days, len(days)):
        train, test = plays[plays.date < days[i]], plays[plays.date == days[i]]
        p = fit(train)
        k = keep(test, p)
        folds.append({"date": days[i], "n": int(len(test)), "kept": int(k.sum()), "base_u": float(test.units.sum()),
                      "kept_u": float(test[k].units.sum()), "blocked_u": float(test[~k].units.sum())})
    return {"rule": rule, "folds": folds, "params_now": fit(plays)}


def score(wf: dict, seed: int = 7, n_boot: int = 2000) -> dict:
    f = wf["folds"]
    if not f:
        return {"rule": wf["rule"], "adopt": False, "why": ["no out-of-sample days yet"], "params": wf["params_now"]}
    n = sum(x["n"] for x in f)
    kept = sum(x["kept"] for x in f)
    base_u, kept_u = sum(x["base_u"] for x in f), sum(x["kept_u"] for x in f)
    gain = kept_u - base_u                       # = -(units of blocked plays)
    half = len(f) // 2 or 1
    g1 = sum(x["kept_u"] - x["base_u"] for x in f[:half])
    g2 = sum(x["kept_u"] - x["base_u"] for x in f[half:])
    gains = np.array([x["kept_u"] - x["base_u"] for x in f])
    rng = np.random.default_rng(seed)
    boot = float((rng.choice(gains, size=(n_boot, len(gains))).sum(1) > 0).mean()) if len(gains) else 0.0
    roi_b = base_u / n if n else 0.0
    roi_k = kept_u / kept if kept else 0.0
    why = []
    if gain < MIN_GAIN_U:
        why.append(f"gain {gain:+.2f}u under {MIN_GAIN_U}u")
    if roi_k <= roi_b:
        why.append(f"kept ROI {100 * roi_k:.1f}% not above baseline {100 * roi_b:.1f}%")
    if len(f) >= 2 and not (g1 > 0 and g2 > 0):
        why.append(f"gain not in both halves ({g1:+.2f}u, {g2:+.2f}u)")
    if boot < MIN_BOOT:
        why.append(f"bootstrap P(gain>0) {boot:.2f} under {MIN_BOOT}")
    if kept < MIN_KEPT:
        why.append(f"only {kept} plays kept (need {MIN_KEPT})")
    if n - kept < MIN_BLOCKED:
        why.append(f"only {n - kept} plays blocked (need {MIN_BLOCKED})")
    probation = (not why) or all(w.startswith("bootstrap") for w in why) and boot >= PROBATION_BOOT
    top_day = float(gains.max()) if len(gains) else 0.0
    one_day = bool(gain > 0 and top_day / gain >= 0.6)
    return {"rule": wf["rule"], "one_day_share_high": one_day, "adopt": not why, "probation": bool(probation and why), "why": why, "oos_days": len(f), "oos_plays": n, "kept": kept,
            "base_units": round(base_u, 2), "kept_units": round(kept_u, 2), "gain_units": round(gain, 2),
            "base_roi": round(100 * roi_b, 1), "kept_roi": round(100 * roi_k, 1), "half_gains": [round(g1, 2), round(g2, 2)],
            "boot_p_gain": round(boot, 3), "params": wf["params_now"]}


# ----------------------------------------------------------------------------------------------- segments report
def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = w / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def segment_table(plays: pd.DataFrame, by: list[str]) -> list[dict]:
    out = []
    for k, x in plays.groupby(by):
        n = len(x)
        w = int((x.result == "W").sum())
        dec = int((x.result != "P").sum())
        lo, hi = wilson(w, dec)
        clv = pd.to_numeric(x.clv, errors="coerce")
        split = None
        if "market" in x.columns:
            from .tracking import clv_breakdown
            split = clv_breakdown(x)
        mixed = split is not None and len({v["unit"] for v in split.values()}) > 1
        row = {"segment": "|".join(map(str, k if isinstance(k, tuple) else (k,))), "n": n, "w": w,
                    "l": int((x.result == "L").sum()), "units": round(float(x.units.sum()), 2),
                    "roi": round(100 * float(x.units.sum()) / n, 1), "win_ci95": f"{100 * lo:.0f}-{100 * hi:.0f}%",
                    "clv_avg": round(float(clv.mean()), 2) if clv.notna().any() and not mixed else None,
                    "beat_close_pct": round(100 * float((clv > 0).mean()), 0) if clv.notna().any() else None}
        clv_p = _mean_clv_pct(x)
        row["clv_ev_pct_avg"] = round(clv_p, 2) if clv_p == clv_p else None
        if split is not None:
            row["clv_by_market"] = split
        out.append(row)
    return sorted(out, key=lambda r: -r["n"])


# ----------------------------------------------------------------------------------------------- state
def load_rules(path: Path | None = None) -> dict:
    import os
    path = path or Path(os.environ.get("LOCKSAI_LEARNED_RULES", str(RULES_FILE)))
    try:
        d = json.loads(Path(path).read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


ROLLBACK_COOLDOWN_DAYS = 21


def _log(e: dict, path: Path = LOG_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(e, default=str) + "\n")


def recently_rolled_back(log_path: Path, asof: dt.date, days: int = ROLLBACK_COOLDOWN_DAYS) -> set[str]:
    """Rules rolled back within the last N days in learn_log.jsonl, so they are not immediately re-adopted."""
    if not log_path or not Path(log_path).exists():
        return set()
    cutoff = (asof - dt.timedelta(days=days)).isoformat()
    out: set[str] = set()
    try:
        for line in Path(log_path).read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            edate = str(entry.get("asof") or entry.get("at") or "")[:10]
            if edate and edate < cutoff:
                continue
            for ch in entry.get("changes") or []:
                if isinstance(ch, dict) and ch.get("action") == "rollback" and ch.get("rule"):
                    out.add(str(ch["rule"]))
    except Exception:
        return set()
    return out


def rollback_check(plays: pd.DataFrame, rules: dict) -> list[dict]:
    """Remove adopted rules whose blocked plays did better than their kept plays since adoption."""
    out = []
    for name, r in list((rules.get("adopted") or {}).items()):
        since = r.get("adopted_on", "9999")
        bname, scope = base_name(name)
        src = lean_source(name)
        post = scoped(plays if src is None else plays[plays.source == src], scope)
        post = post[post.date >= since]
        if bname not in RULES or post.empty:
            continue
        k = RULES[bname][1](post, r.get("params", {}))
        blocked, kept = post[~k], post[k]
        if len(blocked) < ROLLBACK_MIN_N:
            continue
        rb = blocked.units.sum() / len(blocked)
        rk = kept.units.sum() / len(kept) if len(kept) else 0.0
        if rb > rk and rb > 0:
            out.append({"rule": name, "blocked_n": int(len(blocked)), "blocked_roi": round(100 * rb, 1),
                        "kept_roi": round(100 * rk, 1)})
    return out


def run(asof: dt.date, apply: bool = False, tracking: Path = TRACKING, bets: Path = BETS,
        rules_path: Path | None = None, log_path: Path = LOG_FILE) -> dict:
    import os
    rules_path = Path(rules_path or os.environ.get("LOCKSAI_LEARNED_RULES", str(RULES_FILE)))
    every = load_plays(tracking, bets, tuple(dict.fromkeys(PLAY_SOURCES + LEAN_SOURCES)))
    plays = every[every.source.isin(PLAY_SOURCES)]
    rules = load_rules(rules_path)
    rules.setdefault("adopted", {})
    rolled = rollback_check(every, rules)
    results = []
    for scope in SCOPES:
        sub = scoped(plays, scope)
        for name in RULES:
            if name == "lean_min_gap" or (scope != "all" and name not in PER_SPORT_RULES):
                continue
            s = score(walk_forward(sub, name))
            s["rule"] = name if scope == "all" else f"{name}@{scope}"
            s["scope"], s["scope_plays"] = scope, int(len(sub))
            results.append(s)
    for src in LEAN_SOURCES:                 # tracking-only leans: each sport learns its own minimum model gap
        for sport in LEAN_SPORTS:
            sub = every[(every.source == src) & (every.sport.astype(str).str.lower() == sport)]
            name = f"lean_min_gap:{src}@{sport}"
            if len(sub) < LEAN_MIN_ROWS:
                results.append({"rule": name, "scope": sport, "scope_plays": int(len(sub)), "adopt": False,
                                "probation": False, "why": [f"only {len(sub)} graded rows (need {LEAN_MIN_ROWS})"],
                                "params": {"min_gap": None}})
                continue
            s = score(walk_forward(sub, "lean_min_gap"))
            s["rule"], s["scope"], s["scope_plays"] = name, sport, int(len(sub))
            results.append(s)
    changes = []
    if apply:
        for rb in rolled:
            prev = rules["adopted"].pop(rb["rule"], None)
            changes.append({"action": "rollback", **rb, "previous": prev})
        rules.setdefault("probation", {})
        for rb in rollback_check(every, {"adopted": rules["probation"]}):
            prev = rules["probation"].pop(rb["rule"], None)
            changes.append({"action": "rollback", "tier": "probation", **rb, "previous": prev})
        cooldown = recently_rolled_back(log_path, asof) | {c["rule"] for c in changes if c.get("action") == "rollback"}
        for s in results:
            name = s["rule"]
            if name in cooldown:
                continue
            if s.get("probation"):
                params = s["params"]
                if base_name(name)[0] == "segment_blocks":
                    params = {"blocked_segments": params.get("blocked_segments", [])[:MAX_RULES]}
                if name not in rules["adopted"] and rules["probation"].get(name, {}).get("params") != params:
                    prev = rules["probation"].get(name)
                    rules["probation"][name] = {"params": params, "adopted_on": asof.isoformat(),
                                                "oos": {k: s[k] for k in ("oos_plays", "kept", "gain_units", "base_roi",
                                                                           "kept_roi", "boot_p_gain")}}
                    changes.append({"action": "probation", "rule": name, "params": params, "previous": prev})
            if s["adopt"]:
                rules["probation"].pop(name, None)
                params = s["params"]
                if base_name(name)[0] == "segment_blocks":
                    params = {"blocked_segments": params.get("blocked_segments", [])[:MAX_RULES]}
                if rules["adopted"].get(name, {}).get("params") != params:
                    prev = rules["adopted"].get(name)
                    rules["adopted"][name] = {"params": params, "adopted_on": asof.isoformat(),
                                              "oos": {k: s[k] for k in ("oos_plays", "kept", "gain_units", "base_roi",
                                                                         "kept_roi", "boot_p_gain")}}
                    changes.append({"action": "adopt", "rule": name, "params": params, "previous": prev})
            elif name in rules["adopted"]:
                # refresh params of an adopted rule only when it still passes; otherwise keep it until rollback says no
                pass
        # Record weekly re-evaluation metadata on every active probation rule so Sunday runs confirm recheck.
        eval_by_name = {s["rule"]: s for s in results}
        for pname, pentry in list((rules.get("probation") or {}).items()):
            ev = eval_by_name.get(pname)
            if isinstance(pentry, dict):
                pentry["last_checked"] = asof.isoformat()
                if ev:
                    pentry["last_eval"] = {"adopt": bool(ev.get("adopt")), "probation": bool(ev.get("probation")),
                                           "oos_plays": ev.get("oos_plays"), "why": ev.get("why")}
        rules["updated"] = asof.isoformat()
        rules["n_plays"] = int(len(plays))
        rules["n_lean_rows"] = int((every.source.isin(LEAN_SOURCES)).sum())
        rules["lessons"] = lessons_lines({"results": results, "plays": plays})[:4]
        rules["by_sport"] = {sc: segment_table(scoped(plays, sc), ["source", "seg"]) for sc in SCOPES if sc != "all"}
        rules["evaluated"] = [{k: v for k, v in s.items() if k != "params"} | {"params": s["params"]} for s in results]
        rules_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rules_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rules, indent=2, default=str))
        tmp.replace(rules_path)
        _log({"at": dt.datetime.now(dt.timezone.utc).isoformat(), "asof": asof.isoformat(), "n_plays": int(len(plays)),
              "changes": changes, "results": results}, log_path)
    return {"asof": asof.isoformat(), "n_plays": int(len(plays)), "results": results, "rollbacks": rolled,
            "changes": changes, "plays": plays}


def lessons_lines(res: dict, plays: pd.DataFrame | None = None) -> list[str]:
    """Plain sentences for results.json lessons (no tool or agent mechanics)."""
    plays = res.get("plays") if plays is None else plays
    L = []
    if plays is not None and len(plays):
        sp = {r["segment"]: r for r in segment_table(plays, ["sport"])}
        parts = [f"{k.upper()} {v['w']}-{v['l']} ({v['roi']:+.1f}%)" for k, v in sp.items() if k in ("nba", "nhl", "ncaab")]
        if parts:
            L.append("Our graded plays by sport: " + ", ".join(parts) + ". Every sample is still too small to call.")
    for s in res["results"]:
        if s.get("adopt"):
            L.append(f"Rule adopted, {nice(s['rule'], s['params'])}: on {s['oos_plays']} later plays it never saw, kept plays went "
                     f"{s['kept_roi']:+.1f}% vs {s['base_roi']:+.1f}% for all ({s['gain_units']:+.2f}u).")
        elif s.get("probation"):
            L.append(f"On trial, {nice(s['rule'], s['params'])}: on {s['oos_plays']} later plays it never saw, kept plays went "
                     f"{s['kept_roi']:+.1f}% vs {s['base_roi']:+.1f}% for all ({s['gain_units']:+.2f}u), but "
                     + ("most of that came from one day, " if s.get("one_day_share_high") else "it is not yet statistically solid, ")
                     + "so it only lowers confidence and does not block plays.")
    n_rej = sum(1 for s in res["results"] if not s.get("adopt") and not s.get("probation"))
    if n_rej:
        L.append(f"{n_rej} other rule ideas (per sport and overall) were tested on later days and not adopted.")
    return L


# ----------------------------------------------------------------------------------------------- gate (used by pick_gates)
def check(sport: str, market: str, toward: str, line, price, ev=None, rules: dict | None = None) -> tuple[str, str]:
    """('fail'|'warn'|'pass', why) for one candidate against the adopted and probation rules."""
    rules = load_rules() if rules is None else rules
    seg = segment(sport, market, toward, line, price)
    for tier, status in (("adopted", "fail"), ("probation", "warn")):
        for rule, r in (rules.get(tier) or {}).items():
            p = r.get("params") or {}
            name, scope = base_name(rule)
            if scope != "all" and scope != str(sport).lower():
                continue
            if scope == "all" and name in PER_SPORT_RULES and str(sport).lower() in SCOPES:
                continue        # NBA / NHL / NCAAB learn this rule on their own plays; the pooled version is for the rest
            if name == "segment_blocks" and seg in p.get("blocked_segments", []):
                return status, f"{seg.replace('|', ' ').replace('_', ' ')} has lost on our own record (learned {r.get('adopted_on')}, {tier})"
            if name == "flag_min_ev" and ev is not None and ev == ev and float(ev) < float(p.get("flag_min_ev", 0)):
                return status, f"edge {100 * float(ev):.1f}% is under the learned {100 * float(p['flag_min_ev']):.0f}% bar{'' if scope == 'all' else ' for ' + scope.upper()} ({tier})"
    return "pass", ""


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="walk-forward self-learning from graded plays")
    ap.add_argument("--asof", default=None, help="YYYY-MM-DD (default today PT)")
    ap.add_argument("--apply", action="store_true", help="write history/learned_rules.json (otherwise dry run)")
    a = ap.parse_args(argv)
    from zoneinfo import ZoneInfo
    asof = dt.date.fromisoformat(a.asof) if a.asof else dt.datetime.now(ZoneInfo("America/Los_Angeles")).date()
    res = run(asof, apply=a.apply)
    print(f"learn {asof} ({'apply' if a.apply else 'dry run'}): {res['n_plays']} graded plays")
    for s in res["results"]:
        tier = "ADOPT" if s["adopt"] else "PROBATION" if s.get("probation") else "reject"
        s = {**s, "rule": f"{s['rule']} (n={s.get('scope_plays')})"}
        print(f"  {tier:9} {s['rule']}: gain {s.get('gain_units', 0):+.2f}u, kept ROI {s.get('kept_roi')}% vs {s.get('base_roi')}%, "
              f"boot {s.get('boot_p_gain')}, params {s['params']}" + (f"; why: {'; '.join(s['why'])}" if s["why"] else ""))
    for rb in res["rollbacks"]:
        print("  ROLLBACK", rb)
    for c in res["changes"]:
        print("  change", {k: v for k, v in c.items() if k != "previous"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def lean_allowed(source: str, sport: str, gap, rules: dict | None = None) -> tuple[bool, str]:
    """Adopted per-sport minimum-gap rule for a tracking-only lean (probation rules never filter)."""
    rules = load_rules() if rules is None else rules
    r = (rules.get("adopted") or {}).get(f"lean_min_gap:{source}@{str(sport).lower()}")
    thr = ((r or {}).get("params") or {}).get("min_gap")
    if thr is None or gap is None:
        return True, ""
    try:
        ok = float(gap) >= float(thr)
    except (TypeError, ValueError):
        return True, ""
    return ok, "" if ok else f"model gap {float(gap):g} under the learned {float(thr):g} for {str(sport).upper()}"
