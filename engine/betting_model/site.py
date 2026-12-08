"""Read-only cross-check against the user's public site, https://bettingedge.grok.me.

Only public, unauthenticated HTML pages are read (the same pages any visitor sees): the home board and one game
page per game, /game/<league>/<espn_event_id>. No logins, no private or internal API endpoints, no form
submissions, and the on-demand "Read this game" analysis is never triggered. Requests are few, cached for 20
minutes and sent from 3 threads. Every step fails soft: if the site is down or its layout changes, the caller
gets a status message and an empty table instead of an exception.

What a game page shows (verified against /workspace/site-audit on 2026-12-03):
  * header "AWY at HOM", each team's public money share ("36% money"),
  * a "Consensus" outlet line "HOM -10.5 · total 230.5 · ML +365 / -478" (moneylines listed away / home),
  * per-book lines, and an optional "Feed projection" (a public matchup model's win %, not the site's own),
  * the site has no per-game grade on public pages; grades exist only for slips a user submits, so none are read.
"""
from __future__ import annotations

import gzip
import hashlib
import html as htmlmod
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .config import CACHE
from .fetch import FAILURES, SUCCESSES
from .odds import no_vig

BASE = "https://bettingedge.grok.me"
SOURCE = "bettingedge.grok.me (public pages)"
UA = {"User-Agent": "locksAI read-only cross-check (personal research; public pages only)"}
LEAGUE = {"nba": "nba", "nhl": "nhl", "ncaab": "ncaab"}


def _get(url: str, max_age_s: int = 1200, timeout: int = 20) -> str | None:
    p = CACHE / "bettingedge" / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".html.gz")
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and time.time() - p.stat().st_mtime < max_age_s:
        with gzip.open(p, "rt") as f:
            return f.read()
    err = None
    try:
        r = requests.get(url, headers=UA, timeout=timeout, allow_redirects=True)
        if r.status_code == 200 and "<html" in r.text[:500].lower():
            if "cf-challenge" in r.text or "Just a moment..." in r.text[:2000]:
                err = "bot check page (not bypassed)"
            else:
                with gzip.open(p, "wt") as f:
                    f.write(r.text)
                SUCCESSES[SOURCE] = SUCCESSES.get(SOURCE, 0) + 1
                return r.text
        else:
            err = f"HTTP {r.status_code}"
    except Exception as e:
        err = repr(e)
    FAILURES.append({"source": SOURCE, "url": url, "error": err})
    return None


def page_text(html: str) -> list[str]:
    """Visible text segments of a server-rendered page, in order."""
    body = re.sub(r"<script.*?</script>|<style.*?</style>", "", html, flags=re.S)
    parts = re.split(r"<[^>]+>", body)
    return [t for t in (htmlmod.unescape(x).strip() for x in parts) if t]


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_game_page(html: str) -> dict:
    """Extract what the site shows for one game. Missing pieces are None; raises nothing."""
    out = {"away_abbr": None, "home_abbr": None, "site_spread_home": None, "site_total": None,
           "site_ml_away": None, "site_ml_home": None, "site_money_pct_away": None, "site_money_pct_home": None,
           "site_feed_proj_home": None, "site_books": 0}
    seg = page_text(html)
    if not seg:
        return out
    title = next((s for s in seg if " at " in s and "Betting Edge" in s), "")
    m = re.match(r"(\S+) at (\S+)", title)
    if m:
        out["away_abbr"], out["home_abbr"] = m.group(1), m.group(2)
    a, h = out["away_abbr"], out["home_abbr"]
    # public money share: "<pct>%" followed by "money"
    pcts = [_f(seg[i - 1].rstrip("%")) for i, s in enumerate(seg) if s == "money" and i and seg[i - 1].endswith("%")]
    if len(pcts) >= 2:
        out["site_money_pct_away"], out["site_money_pct_home"] = pcts[0], pcts[1]
    # consensus outlet line
    try:
        i = seg.index("Consensus")
        cons = seg[i + 1]
    except (ValueError, IndexError):
        cons = ""
    ms = re.search(r"(?:^|·\s*)([A-Z0-9&.]{2,6}) ([+-]\d+(?:\.\d+)?)", cons)
    if ms and a and h:
        team, val = ms.group(1), float(ms.group(2))
        out["site_spread_home"] = val if team == h else (-val if team == a else None)
    mt = re.search(r"total (\d+(?:\.\d+)?)", cons)
    out["site_total"] = _f(mt.group(1)) if mt else None
    mm = re.search(r"ML ([+-]\d+) / ([+-]\d+)", cons)
    if mm:
        out["site_ml_away"], out["site_ml_home"] = _f(mm.group(1)), _f(mm.group(2))
    if "Outlets" in seg:
        j = seg.index("Outlets")
        k = seg.index("Market", j) if "Market" in seg[j:] else len(seg)
        out["site_books"] = sum(1 for n in range(j + 1, k - 1)
                                if seg[n] != "Consensus" and re.search(r"(total \d|ML [+-]\d)", seg[n + 1]))
    # feed projection (a public matchup model): "... | HOM | 76 | %"
    if "Feed projection" in seg and h:
        tail = seg[seg.index("Feed projection"):]
        for n, s in enumerate(tail[:-1]):
            if s == h and re.fullmatch(r"\d+(?:\.\d+)?", tail[n + 1]):
                out["site_feed_proj_home"] = float(tail[n + 1]) / 100
                break
    return out


def board_links(html: str) -> list[str]:
    return sorted(set(re.findall(r'href="(/game/[a-z]+/\d+)"', html)))


def fetch_site(proj: pd.DataFrame, threads: int = 3) -> tuple[pd.DataFrame, str]:
    """For each projected game, fetch and parse its public game page. Returns (table, status message)."""
    try:
        home = _get(BASE + "/")
        if home is None:
            return pd.DataFrame(), "site unreachable (home page failed); cross-check skipped"
        links = board_links(home)
        jobs = [(r.sport, str(r.game_id)) for r in proj.itertuples() if r.sport in LEAGUE]

        def one(job):
            sport, gid = job
            html = _get(f"{BASE}/game/{LEAGUE[sport]}/{gid}")
            if html is None:
                return None
            d = parse_game_page(html)
            return {"sport": sport, "game_id": gid, **d}
        with ThreadPoolExecutor(threads) as ex:
            rows = [r for r in ex.map(one, jobs) if r]
        df = pd.DataFrame(rows)
        parsed = int(df.site_spread_home.notna().sum() + df.site_total.notna().sum()) if len(df) else 0
        msg = (f"read {len(df)} of {len(jobs)} game pages ({len(links)} game links on the home board); "
               f"{parsed} line values parsed")
        if len(df) and parsed == 0:
            msg += "; the page layout may have changed (nothing parsed)"
        return df, msg
    except Exception as e:  # fail soft on anything unexpected
        return pd.DataFrame(), f"cross-check failed softly: {e!r}"


def compare(proj: pd.DataFrame, site: pd.DataFrame) -> pd.DataFrame:
    """Join locksAI projections with the site's numbers and label disagreements."""
    if site is None or site.empty:
        return pd.DataFrame()
    p = proj.copy()
    p["game_id"] = p.game_id.astype(str)
    d = p.merge(site, on=["sport", "game_id"], how="inner")
    notes = []
    for _, r in d.iterrows():
        n = []
        if pd.notna(r.site_spread_home) and pd.notna(r.spread_home) and abs(r.site_spread_home - r.spread_home) >= 1.0:
            n.append(f"site spread {r.site_spread_home:+g} vs locksAI market {r.spread_home:+g} (books split or a stale feed)")
        if pd.notna(r.site_total) and pd.notna(r.total) and abs(r.site_total - r.total) >= (0.5 if r.sport == "nhl" else 1.5):
            n.append(f"site total {r.site_total:g} vs locksAI market {r.total:g}")
        if r.sport == "nhl":
            # the puck line is always +/-1.5, so compare win probability against the site's moneyline instead
            if pd.notna(r.site_ml_home) and pd.notna(r.site_ml_away):
                p_site = no_vig(r.site_ml_home, r.site_ml_away)[0]
                if abs(p_site - r.p_home_win) >= 0.06:
                    fav = r.home_name if r.p_home_win > p_site else r.away_name
                    n.append(f"site moneyline implies {100 * p_site:.0f}% home vs locksAI {100 * r.p_home_win:.0f}%: "
                             f"locksAI leans {fav}")
        elif pd.notna(r.site_spread_home):
            gap = r.proj_margin + r.site_spread_home
            if abs(gap) >= 3.0:
                fav = r.home_name if gap > 0 else r.away_name
                n.append(f"locksAI margin {r.proj_margin:+.1f} vs site line {r.site_spread_home:+g}: locksAI leans {fav}")
        if pd.notna(r.site_feed_proj_home) and abs(r.site_feed_proj_home - r.p_home_win) >= 0.10:
            n.append(f"site feed projection {100 * r.site_feed_proj_home:.0f}% vs locksAI {100 * r.p_home_win:.0f}% home win")
        if pd.notna(r.site_money_pct_home) and pd.notna(r.site_money_pct_away):
            lean_home = (r.p_home_win > no_vig(r.site_ml_home, r.site_ml_away)[0]) if r.sport == "nhl" and pd.notna(r.site_ml_home) \
                else (pd.notna(r.spread_home) and r.proj_margin + r.spread_home > 0)
            if r.site_money_pct_home >= 70 and not lean_home:
                n.append(f"public money {r.site_money_pct_home:.0f}% on {r.home_name}, locksAI leans the other way")
            elif r.site_money_pct_away >= 70 and lean_home:
                n.append(f"public money {r.site_money_pct_away:.0f}% on {r.away_name}, locksAI leans the other way")
        notes.append("; ".join(n))
    d["site_notes"] = notes
    d["site_agrees"] = d.site_notes.eq("")
    return d


def markdown_section(cmp: pd.DataFrame, status: str) -> list[str]:
    L = ["## Site vs locksAI agreement (bettingedge.grok.me, public pages, read-only)", "", f"Status: {status}.", ""]
    if cmp is None or cmp.empty:
        L += ["No site data to compare today; nothing here affects the picks.", ""]
        return L
    n, agree = len(cmp), int(cmp.site_agrees.sum())
    sp = cmp.dropna(subset=["site_spread_home", "spread_home"])
    same = int((sp.site_spread_home == sp.spread_home).sum())
    L.append(f"- {agree} of {n} games show no disagreement. Site consensus spread identical to locksAI's market line in "
             f"{same} of {len(sp)} games.")
    fp = cmp.dropna(subset=["site_feed_proj_home"])
    if len(fp):
        L.append(f"- Site 'feed projection' (a public matchup model) vs locksAI home win %: mean absolute gap "
                 f"{100 * (fp.site_feed_proj_home - fp.p_home_win).abs().mean():.1f} points over {len(fp)} games.")
    L.append("- The site publishes no per-game grade on public pages, so grades are not compared.")
    L.append("")
    dis = cmp[~cmp.site_agrees]
    if len(dis):
        L += ["| Sport | Game | Site line / total | locksAI market line / total | locksAI margin | Disagreement |",
              "|---|---|---|---|---|---|"]
        for _, r in dis.iterrows():
            st = f"{r.site_spread_home:+g}" if pd.notna(r.site_spread_home) else "n/a"
            st += f" / {r.site_total:g}" if pd.notna(r.site_total) else " / n/a"
            mk = f"{r.spread_home:+g}" if pd.notna(r.spread_home) else "n/a"
            mk += f" / {r.total:g}" if pd.notna(r.total) else " / n/a"
            L.append(f"| {r.sport.upper()} | {r.away_name} @ {r.home_name} | {st} | {mk} | {r.proj_margin:+.1f} | {r.site_notes} |")
        L.append("")
    return L
