"""Human-readable markdown summary of a backtest run."""
from __future__ import annotations

from .config import REPORTS


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def write_markdown(results: dict, asof) -> str:
    L = [f"# locksAI backtest report (as of {asof})", "",
         "Walk-forward: ratings refit before every game date with only earlier games. All settings were chosen on "
         "2025-26 and frozen; 2026-27 is the out-of-sample test. Market = closing consensus of up to 7 books "
         "(Action Network), else ESPN's DraftKings closing line. ROI is flat 1 unit per flagged bet.", ""]
    for sport, r in results.items():
        p = r["params"]
        L += [f"## {sport.upper()}", ""]
        tuned = {k: p.get(k) for k in ("half_life", "ridge", "carryover", "goal_weight", "trank_weight", "margin_sigma",
                                       "total_sigma", "en_shift", "spread_weight", "ml_weight", "total_weight") if k in p}
        L.append("Tuned settings: " + ", ".join(f"{k}={v}" for k, v in tuned.items()))
        L.append("")
        L.append("| Metric | 2025-26 (tuning) | 2026-27 (test) |")
        L.append("|---|---|---|")
        a, b = r["tuning_season"], r["test_season"]
        rows = [("Games", "games"), ("Model straight-up accuracy", "model_su_accuracy"),
                ("Market straight-up accuracy", "market_su_accuracy"), ("Brier, model", "brier_model"),
                ("Brier, market", "brier_market"), ("Log loss, model", "logloss_model"), ("Log loss, market", "logloss_market"),
                ("Margin MAE, model", "margin_mae_model"), ("Margin MAE, market (closing spread)", "margin_mae_market"),
                ("Total MAE, model", "total_mae_model"), ("Total MAE, market", "total_mae_market"),
                ("Goals MAE per team, model", "goals_mae_model")]
        for name, k in rows:
            if k in a or k in b:
                L.append(f"| {name} | {a.get(k, '')} | {b.get(k, '')} |")
        L.append("")
        if "ats_model_side_vs_closing_spread" in b:
            L.append("Raw model side against the spread (52.4% breaks even at -110):")
            L.append("")
            L.append("| Line | Model disagreement | 2025-26 W-L (win %) | 2026-27 W-L (win %) | 2026-27 95% CI |")
            L.append("|---|---|---|---|---|")
            for key, lab in (("ats_model_side_vs_closing_spread", "closing"), ("ats_model_side_at_opening_spread", "opening")):
                for k, v in b.get(key, {}).items():
                    u = a.get(key, {}).get(k, {})
                    us = f"{u['W']}-{u['L']} ({_pct(u['win_pct'])})" if u else ""
                    L.append(f"| {lab} | {k.replace('|', '')} | {us} | {v['W']}-{v['L']} ({_pct(v['win_pct'])}) | {v['win_pct_95ci']} |")
            L.append("")
        if "open_to_close_spread_movement" in b:
            L.append("Did the spread move toward the model's side between open and close? (50% = no signal)")
            L.append("")
            L.append("| Model vs opening line | 2025-26 moved toward model | 2026-27 games (moved) | 2026-27 moved toward model | 2026-27 avg pts toward model |")
            L.append("|---|---|---|---|---|")
            for k, v in b["open_to_close_spread_movement"].items():
                u = a.get("open_to_close_spread_movement", {}).get(k, {})
                L.append(f"| {k.replace('|', '')} | {_pct(u.get('moved_toward_model_pct'))} ({u.get('line_moved', '')} moved) | "
                         f"{v['games']} ({v['line_moved']}) | {_pct(v['moved_toward_model_pct'])} | {v['avg_points_toward_model']} |")
            L.append("")
        for lab, ev in (("2025-26 tuning (in-sample)", a), ("2026-27 test", b)):
            ef = ev.get("edge_finder_flat_1u", {})
            if ef:
                L.append(f"Edge-finder flagged bets, {lab}:")
                L.append("")
                L.append("| Market | Bets | W-L-P | ROI (best price) | 95% CI | ROI (median price) | Avg claimed EV |")
                L.append("|---|---|---|---|---|---|---|")
                for mk, v in ef.items():
                    L.append(f"| {mk} | {v['bets']} | {v['W']}-{v['L']}-{v['P']} | {_pct(v['roi_best_price'])} | "
                             f"{v['roi_best_95ci']} | {_pct(v['roi_median_price'])} | {_pct(v['avg_claimed_ev'])} |")
                L.append("")
        bw = {k: v for k, v in p.items() if k.endswith("_weight_logloss")}
        if bw:
            L.append("Blend-weight check on 2025-26 (log loss of w*model + (1-w)*market; lower is better):")
            L.append("")
            for k, v in bw.items():
                L.append(f"- {k.replace('_weight_logloss', '')}: " + ", ".join(f"w={w}: {x}" for w, x in v.items()))
            L.append("")
    path = REPORTS / f"backtest_{asof}.md"
    path.write_text("\n".join(L) + "\n")
    return str(path)
