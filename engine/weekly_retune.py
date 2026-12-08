#!/usr/bin/env python3
"""Weekly, gated recalibration of the base model with an automatic rollback guard.

  python weekly_retune.py --asof 2026-12-07                  # DRY RUN: compute candidate, apply the gate, write report only
  python weekly_retune.py --asof 2026-12-07 --apply          # adopt candidates that pass the gate (dated backup first)
  python weekly_retune.py --asof 2026-12-14 --rollback-check [--apply]   # undo an adopted retune that went bad out of sample

What it does (nba, nhl, ncaab; football has its own football_backtest.py):
  * Rating hyper-parameters stay frozen. Only the calibration layer is refit (probability scales, total bias, empty-net
    shift, market blend weights) on the TUNING season (2025-26), exactly as `backtest.py --reuse-hyper` does.
  * The candidate and the live parameters are both scored on the TEST season (2026-27 to date, never used to fit them).
  * GATE (all must hold): at least --min-test-games test games; win log loss better by >= 0.0003 over the whole test
    season AND in both halves of it (split by date); margin error not worse (calibration cannot move margin error, so
    "not worse" is the right test). Otherwise nothing changes.
  * Applying keeps only the base-calibration keys that changed; injury/factors/other sections are never touched.
    A dated backup of calibration.json goes to history/versions/ first and every decision is logged to
    history/retune_log.jsonl (with the previous values, which is what the rollback uses).
  * ROLLBACK GUARD: for an adopted retune that is >= 7 days old with >= 100 games played since, if the current
    parameters are worse than the previous ones on those post-adoption games (log loss worse by >= 0.001 and margin
    error worse), the previous values are restored.
Honest limit: the test season is reused each week, so repeated gates inflate it a little; the two-halves rule, the
minimum gain and the small step size are the guard. The live results (CLV) are too few to gate on yet.
Never runs git. Exit code is 0 unless the script itself crashes.
"""
import argparse
import datetime as dt
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np

from betting_model.backtest import _logloss, calibrate, fit_blend_weights, walk_forward
from betting_model.config import REPORTS, ROOT, SPORTS
from betting_model.model import PARAMS_FILE, finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

LOG = ROOT / "history" / "retune_log.jsonl"
VERSIONS = ROOT / "history" / "versions"
CHANGELOG = ROOT / "CHANGELOG.md"
MIN_LL_GAIN = 0.0003
ROLLBACK_LL = 0.001
BASE_KEYS_SKIP = ("injury", "factors", "factors_asof", "tuned_on", "stats_blend")


def metrics(f) -> dict:
    y = (f.home_score > f.away_score).to_numpy(float)
    m = (f.home_score - f.away_score).to_numpy(float)
    return {"n": int(len(f)), "logloss": float(_logloss(f.p_home_win, y)),
            "margin_mae": float(np.mean(np.abs(m - f.proj_margin)))}


def halves(f):
    f = f.sort_values("date")
    cut = sorted(f.date)[len(f) // 2]
    return f[f.date <= cut], f[f.date > cut]


def gate(live: dict, cand: dict, live_h: list, cand_h: list, min_n: int = 300) -> tuple[bool, list[str]]:
    """Pure decision rule (unit-tested). live/cand are metrics() dicts; *_h are [first_half, second_half] logloss."""
    why = []
    if cand["n"] < min_n:
        why.append(f"only {cand['n']} test games (need {min_n})")
    if not live["logloss"] - cand["logloss"] >= MIN_LL_GAIN:
        why.append(f"log loss {live['logloss']:.5f} to {cand['logloss']:.5f} is not better by {MIN_LL_GAIN}")
    for i, (a, b) in enumerate(zip(live_h, cand_h), 1):
        if not b < a:
            why.append(f"half {i} log loss {a:.5f} to {b:.5f} did not improve")
    if cand["margin_mae"] > live["margin_mae"] + 1e-9:
        why.append(f"margin error {live['margin_mae']:.4f} to {cand['margin_mae']:.4f} got worse")
    return (not why), why


def should_rollback(cur: dict, prev: dict, min_n: int = 100) -> tuple[bool, str]:
    """Pure rollback rule (unit-tested): current params worse than the previous ones on post-adoption games."""
    if cur["n"] < min_n:
        return False, f"only {cur['n']} games since adoption (need {min_n})"
    worse_ll = cur["logloss"] - prev["logloss"] >= ROLLBACK_LL
    worse_mae = cur["margin_mae"] > prev["margin_mae"]
    return (worse_ll and worse_mae), (f"log loss {prev['logloss']:.5f} to {cur['logloss']:.5f}, "
                                       f"margin error {prev['margin_mae']:.4f} to {cur['margin_mae']:.4f}")


def _read():
    return json.loads(PARAMS_FILE.read_text())


def _write(doc: dict):
    tmp = PARAMS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, default=str))
    os.replace(tmp, PARAMS_FILE)


def backup(tag: str) -> Path:
    VERSIONS.mkdir(parents=True, exist_ok=True)
    p = VERSIONS / f"calibration_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{tag}.json"
    shutil.copy2(PARAMS_FILE, p)
    for old in sorted(VERSIONS.glob("calibration_*.json"))[:-40]:  # keep the newest 40
        old.unlink()
    return p


def log_entry(e: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(e, default=str) + "\n")


def changelog(line: str):
    txt = CHANGELOG.read_text() if CHANGELOG.exists() else "# locksAI changelog\n"
    CHANGELOG.write_text(txt.rstrip("\n") + "\n" + line + "\n")


def candidate(sport: str, asof: dt.date, min_n: int):
    cfg = SPORTS[sport]
    live = load_params(sport)
    games = add_rest(load_sport(sport, asof))
    tune_s, tune_e = cfg.seasons["2025-26"]
    test_s = cfg.seasons["2026-27"][0]
    end = (asof - dt.timedelta(days=1)).isoformat()
    comp_tune = walk_forward(sport, games, tune_s, tune_e, live)
    new = {}
    new.update(calibrate(sport, comp_tune, live))
    new.update(fit_blend_weights(sport, finalize(sport, comp_tune, {**live, **new}), {**live, **new}))
    cand = {**live, **new}
    comp_test = walk_forward(sport, games, test_s, end, live)  # hyper-parameters identical, so components are shared
    f_live, f_cand = finalize(sport, comp_test, live), finalize(sport, comp_test, cand)
    ml, mc = metrics(f_live), metrics(f_cand)
    hl = [metrics(h)["logloss"] for h in halves(f_live)]
    hc = [metrics(h)["logloss"] for h in halves(f_cand)]
    ok, why = gate(ml, mc, hl, hc, min_n)
    changed = {k: v for k, v in new.items() if live.get(k) != v}
    return {"sport": sport, "adopt": ok, "reasons": why, "live": ml, "candidate": mc, "halves_live": hl,
            "halves_candidate": hc, "changed": changed, "previous": {k: live.get(k) for k in changed}}


def apply_candidate(res: dict, asof: dt.date) -> str:
    sport = res["sport"]
    bk = backup(f"before_retune_{sport}")
    doc = _read()
    doc[sport] = {**doc.get(sport, {}), **{k: v for k, v in res["changed"].items() if k not in BASE_KEYS_SKIP}}
    doc[sport]["retuned_asof"] = str(asof)
    _write(doc)
    changelog(f"- {asof} | Weekly retune ADOPTED ({sport}): {', '.join(sorted(res['changed']))} | 2026-27 test, {res['candidate']['n']} games: "
              f"log loss {res['live']['logloss']:.5f} to {res['candidate']['logloss']:.5f}, margin MAE {res['live']['margin_mae']:.4f} to "
              f"{res['candidate']['margin_mae']:.4f}, better in both halves. Rollback: restore {bk.name} from history/versions/")
    return str(bk)


def rollback_check(asof: dt.date, apply: bool) -> list[dict]:
    out = []
    if not LOG.exists():
        return out
    entries = []
    for n, l in enumerate(LOG.read_text().splitlines(), 1):
        if not l.strip():
            continue
        try:
            e = json.loads(l)
            if not isinstance(e, dict):
                raise ValueError("not a JSON object")
        except ValueError as ex:   # a damaged line must not stop the weekly run
            out.append({"line": n, "status": f"skipped unreadable log line: {ex}"})
            continue
        entries.append(e)
    rolled = {e.get("rolled_back_of") for e in entries if e.get("rolled_back_of")}
    for e in entries:
        if not e.get("applied") or not e.get("id") or e["id"] in rolled:
            continue
        try:
            applied = dt.date.fromisoformat(str(e["asof"]))
        except (KeyError, ValueError):
            out.append({"id": e.get("id"), "sport": e.get("sport"), "status": "skipped: missing or bad 'asof' date"})
            continue
        if not e.get("sport"):
            out.append({"id": e["id"], "status": "skipped: missing sport"})
            continue
        if (asof - applied).days < 7:
            out.append({"id": e["id"], "sport": e["sport"], "status": "too recent (under 7 days)"})
            continue
        sport = e["sport"]
        if not isinstance(e.get("previous"), dict):
            out.append({"id": e["id"], "sport": sport, "status": "skipped: no previous values recorded"})
            continue
        cfg = SPORTS[sport]
        cur = load_params(sport)
        prev = {**cur, **e["previous"]}
        games = add_rest(load_sport(sport, asof))
        try:
            comp = walk_forward(sport, games, applied.isoformat(), (asof - dt.timedelta(days=1)).isoformat(), cur)
            if comp.empty:
                out.append({"id": e["id"], "sport": sport, "status": "no games since adoption"})
                continue
            mc, mp = metrics(finalize(sport, comp, cur)), metrics(finalize(sport, comp, prev))
            bad, txt = should_rollback(mc, mp)
        except Exception as ex:   # one broken entry must not stop the retune that follows
            out.append({"id": e["id"], "sport": sport, "status": f"skipped: rollback check error {ex!r}"})
            continue
        rec = {"id": e["id"], "sport": sport, "rollback": bad, "detail": txt, "games": mc["n"]}
        if bad and apply:
            bk = backup(f"before_rollback_{sport}")
            doc = _read()
            doc[sport] = {**doc[sport], **e["previous"]}
            _write(doc)
            changelog(f"- {asof} | Weekly retune ROLLED BACK ({sport}) | {txt} over {mc['n']} games since {applied}; "
                      f"previous values restored (backup {bk.name})")
            log_entry({"id": f"rb-{e['id']}", "rolled_back_of": e["id"], "asof": str(asof), "sport": sport, "backup": str(bk)})
            rec["restored"] = True
        out.append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--sports", default="nba,nhl,ncaab")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--rollback-check", action="store_true")
    ap.add_argument("--min-test-games", type=int, default=300)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    REPORTS.mkdir(exist_ok=True)
    if a.rollback_check:
        res = rollback_check(asof, a.apply)
        print(json.dumps(res, indent=1))
        raise SystemExit(0)
    results, lines = [], [f"# Weekly retune {asof} ({'APPLY' if a.apply else 'dry run'})", ""]
    for sport in a.sports.split(","):
        t0 = time.time()
        try:
            r = candidate(sport, asof, a.min_test_games)
        except Exception as ex:
            r = {"sport": sport, "adopt": False, "reasons": [f"error {ex!r}"], "changed": {}}
        r["applied"] = False
        if r["adopt"] and r["changed"] and a.apply:
            r["backup"] = apply_candidate(r, asof)
            r["applied"] = True
        r["id"] = f"{asof}-{sport}"
        r["asof"] = str(asof)
        log_entry({k: v for k, v in r.items() if k != "reasons"} | {"reasons": r.get("reasons", []), "dry_run": not a.apply})
        results.append(r)
        verdict = "ADOPT" if r["adopt"] else "keep current"
        lines.append(f"- {sport.upper()}: {verdict}" + ("" if r["adopt"] else f" ({'; '.join(r['reasons'])})")
                     + f" | changed keys: {sorted(r.get('changed', {}))}"
                     + (f" | live {r['live']['logloss']:.5f}/{r['live']['margin_mae']:.4f} vs candidate "
                        f"{r['candidate']['logloss']:.5f}/{r['candidate']['margin_mae']:.4f} (n={r['live']['n']})" if "live" in r else "")
                     + f" [{time.time() - t0:.0f}s]")
    (REPORTS / f"retune_{asof}.md").write_text("\n".join(lines) + "\n")
    (REPORTS / f"retune_{asof}.json").write_text(json.dumps(results, indent=1, default=str))
    print("\n".join(lines))
