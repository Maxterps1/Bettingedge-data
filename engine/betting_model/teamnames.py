"""Clean ESPN team names. For some small schools ESPN's displayName repeats the school, for example
"Wheaton (MA) WHEATON (MA)" (location "Wheaton (MA)", name "WHEATON (MA)") or "Cornerstone CORNERSTNE"."""
from __future__ import annotations


def _is_caps(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def clean_team_name(team: dict | None) -> str:
    """ESPN team dict -> display name, with the doubled "School SCHOOL" form turned into just the school.

    Only changes a name when displayName is exactly "<location> <name>" and the name is an all-caps shout
    or a case-insensitive repeat of the location. Normal names ("Brown Bears", "Utah Jazz") are unchanged."""
    t = team or {}
    disp = str(t.get("displayName") or "").strip()
    loc = str(t.get("location") or "").strip()
    name = str(t.get("name") or "").strip()
    if not disp or not loc or not name or disp.lower() == loc.lower():
        return disp
    if disp.lower() == f"{loc} {name}".lower() and (name.lower() == loc.lower() or _is_caps(name)):
        return loc or str(t.get("shortDisplayName") or "").strip() or disp
    return disp
