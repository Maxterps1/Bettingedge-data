#!/usr/bin/env python3
"""Count reversed (side-swapped) moneylines in odds_check.json.
A book's ML pair is 'reversed' when, from at least 2 other lines for the same game, the book's no-vig home probability
differs from the median of the others by > 0.05 and sits on the other side of 50%, and its own spread favorite (when it has
a non-pick'em spread, parsed from the spread text) does not back its ML favorite.
  python ci/check_reversed_ml.py odds_check.json"""
import json, re, statistics, sys

def imp(o):
    o = float(str(o).replace("+", ""))
    return 100 / (o + 100) if o > 0 else -o / (-o + 100)

def spread_fav_home(l, game):
    """True home favorite / False away favorite / None. spread text names the favored team: 'Carolina Hurricanes -1.5'."""
    s = l.get("spread") or ""
    m = re.match(r"^(.*?)\s*([+-]?\d+(?:\.\d+)?|PK|pk)?$", s.strip())
    if not m or not m.group(1):
        return None
    num = m.group(2)
    if num is None or num.upper() == "PK":
        return None
    try:
        if abs(float(num)) < 1e-9:
            return None
    except ValueError:
        return None
    team = m.group(1).strip().lower()
    away, _, home = game.partition(" at ")
    if team == home.strip().lower():
        return True
    if team == away.strip().lower():
        return False
    return None

def check(doc):
    out = []
    for g in doc["games"]:
        lines = g.get("lines") or []
        probs = []
        for l in lines:
            try:
                h, a = imp(l["moneyline_home"]), imp(l["moneyline_away"])
                probs.append(h / (h + a))
            except (KeyError, ValueError, TypeError):
                probs.append(None)
        for i, l in enumerate(lines):
            p = probs[i]
            if p is None:
                continue
            others = [v for j, v in enumerate(probs) if j != i and v is not None]
            if len(others) < 2:
                continue
            med = statistics.median(others)
            if not ((p - 0.5) * (med - 0.5) < 0 and abs(p - med) > 0.05):
                continue
            sf = spread_fav_home(l, g["game"])
            if sf is not None and sf == (p > 0.5):
                continue     # own spread backs its ML favorite
            out.append((g["sport"], g["game"], l.get("book"), l.get("via"), l.get("moneyline_home"), l.get("moneyline_away"),
                        round(med, 3), round(p, 3)))
    return out

if __name__ == "__main__":
    r = check(json.load(open(sys.argv[1])))
    print(f"reversed moneylines: {len(r)}")
    for x in r:
        print("  ", x)
