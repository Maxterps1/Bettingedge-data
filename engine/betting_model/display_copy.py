"""Plain wording for published display text. Does not change predictions or betting rules."""
from __future__ import annotations

import re

CALIBRATION_START = (
    "The adjusted win chance starts with the sportsbooks' chance and moves part of the way toward the combined "
    "model and market estimate. How far it moves depends on the sport and bet type. This adjustment was fit using "
    "past results from "
)
OLD_CALIBRATION_START = (
    "p_calibrated = p_market + k x (p_blended - p_market), k from 0 to 1 per sport and market group, fit by log loss on "
)


def plain_calibration(block: dict) -> dict:
    if isinstance(block.get("method"), str):
        block["method"] = (block["method"]
                           .replace(OLD_CALIBRATION_START, CALIBRATION_START)
                           .replace("Platt and isotonic fits are reported for comparison.",
                                    "Other adjustment methods were tested for comparison."))
    if isinstance(block.get("note"), str):
        block["note"] = (block["note"]
                         .replace("'model_raw' is locksAI's own number", "'The model' is locksAI's own number")
                         .replace("'pick_probability' is", "the win chance used for picks is")
                         .replace("'market' is", "the market column is"))
    return block

def injury_status(note: dict) -> str:
    status = str(note.get("status") or "")
    impact = str(note.get("impact") or "")
    m = re.search(r",\s*worth\s+([+-]?\d+(?:\.\d+)?\s+(?:pts?|points?|goals?))\s*$", status, re.I)
    if m and impact and m.group(1) == impact:
        status = status[:m.start()].rstrip()
    status = re.sub(r"PORPAGATU!?\s+([+-]?\d+(?:\.\d+)?)", r"points over replacement per adjusted game \1", status)
    status = re.sub(r"\bBPM\s+([+-]?\d+(?:\.\d+)?)", r"box plus/minus \1", status)
    return status


def last7_text(last: dict) -> str:
    if not any(last[k] for k in ("wins", "losses", "pushes")):
        return "Last 7 days: no graded plays"
    return f"Last 7 days: {last['wins']}-{last['losses']}-{last['pushes']}, {last['units']} units"


def plain_parlay_note(note: str) -> str:
    note = re.sub(r"\bzero spreads or totals\b", "no spreads or totals", note, flags=re.I)
    note = re.sub(r"\bpassed (?:all|the|every) gates\b", "passed every check", note, flags=re.I)
    return re.sub(r"\s*\(fewer than (\d+) solid legs\)\.?",
 r". A parlay needs at least \1 qualifying picks.", note, flags=re.I)


def plain_move(move: dict) -> str:
    change = str(move.get("change") or "")
    m = re.match(r"^[+-]?\d+(?:\.\d+)?%\s+relative\s+toward\s+(.+)$", change, re.I)
    if not m:
        return change
    team = m.group(1)
    pattern = r"^(.+?)\s+(\d+(?:\.\d+)?)%\s+win chance(?:\s*\(no-vig\))?$"
    a = re.match(pattern, str(move.get("from") or ""), re.I)
    b = re.match(pattern, str(move.get("to") or ""), re.I)
    if a and b and a.group(1) == b.group(1):
        same = a.group(1) == team
        start = float(a.group(2)) if same else 100 - float(a.group(2))
        end = float(b.group(2)) if same else 100 - float(b.group(2))
        if end > start:
            return f"Win chance for {team} rose from {start:g}% to {end:g}%"
        if end < start:
            return f"Win chance for {team} fell from {start:g}% to {end:g}%"
        return f"Win chance for {team} stayed at about {end:g}%"
    return f"The line moved toward {team}"
