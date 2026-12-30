"""KenPom college basketball ratings (added 2026-12-22, owner subscribed Dec 21, 2026).

Logs in to kenpom.com with KENPOM_EMAIL (environment or the private /workspace/betting-model/.env, never committed)
and KENPOM_PASSWORD (Vault environment secret; never printed, logged or written anywhere) and reads the main
Pomeroy ratings table: rank, team, conference, W-L, AdjEM (NetRtg), AdjO, AdjD, AdjT, Luck, SOS.

KenPom's login handler answers with an "error logging in" page even when the login worked (kenpompy documents the
same), so success is checked on the next page ("Logged in as"). The ratings table is also served to logged-out
visitors today; if the login fails but the table is public, the public copy is used and the status says so.

Cache: data_cache/kenpom_ratings.json (TTL 12 h) and data_cache/kenpom_status.json for health.json. Every failure is
soft: a fresh or stale saved copy is returned when possible, else {} -- the pipeline and GitHub Actions (where
KENPOM_PASSWORD is absent) never crash on KenPom.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from pathlib import Path

from .config import CACHE, ROOT

BASE = "https://kenpom.com/"
LOGIN = "https://kenpom.com/handlers/login_handler.php"
RATINGS = CACHE / "kenpom_ratings.json"
STATUS = CACHE / "kenpom_status.json"
TTL_H = 12.0
FALLBACK_AGE_H = 26.0     # non-primary runners refresh only when saved ratings are older than this
MIN_ATTEMPT_GAP_H = 20.0  # at most about one KenPom visit a day per runner
REFUSAL_COOLDOWN_H = 12.0  # pause after KenPom refuses the page itself
DAILY_GAP_H = 6.0         # the daily backup job: guards against repeated manual reruns the same morning
MIN_TEAMS = 300
SEED_SUFFIX = re.compile(r"\s+\d+$")


def _env_file() -> dict:
    out = {}
    try:
        for line in (ROOT / ".env").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return out


def credentials() -> tuple:
    email = os.environ.get("KENPOM_EMAIL")
    pw = os.environ.get("KENPOM_PASSWORD")
    if not email or not pw:
        f = _env_file()
        email = email or f.get("KENPOM_EMAIL")
        pw = pw or f.get("KENPOM_PASSWORD")
    return (email or None), (pw or None)


def configured() -> bool:
    e, p = credentials()
    return bool(e and p)


def _num(x):
    try:
        return float(str(x).replace("+", "").strip())
    except (TypeError, ValueError):
        return None


def parse_ratings(html: str) -> dict:
    """{team: {rank, team, conf, wins, losses, adj_em, adj_o, adj_d, adj_t, luck, sos, ...}} from the KenPom main
    ratings table (id='ratings-table')."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html or "", "lxml")
    table = soup.find("table", id="ratings-table")
    if table is None:
        return {}
    body = table.find("tbody") or table
    out = {}
    for tr in body.find_all("tr", recursive=False):
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 11:
            continue
        v = [td.get_text(" ", strip=True) for td in tds]
        if not v[0].strip().isdigit():
            continue          # repeated header rows inside the body
        a = tr.find("a", href=re.compile(r"team\.php"))
        team = (a.get_text(" ", strip=True) if a else v[1]).strip()
        team = SEED_SUFFIX.sub("", team)
        wl = re.match(r"(\d+)\s*-\s*(\d+)", v[3] or "")
        rec = {"rank": int(v[0]), "team": team, "conf": v[2],
               "wins": int(wl.group(1)) if wl else None, "losses": int(wl.group(2)) if wl else None,
               "adj_em": _num(v[4]), "adj_o": _num(v[5]), "adj_o_rank": _num(v[6]),
               "adj_d": _num(v[7]), "adj_d_rank": _num(v[8]), "adj_t": _num(v[9]), "adj_t_rank": _num(v[10])}
        if len(v) > 13:
            rec["luck"], rec["luck_rank"] = _num(v[11]), _num(v[12])
            rec["sos"], rec["sos_rank"] = _num(v[13]), (_num(v[14]) if len(v) > 14 else None)
        if rec["adj_em"] is None or rec["adj_o"] is None or rec["adj_d"] is None:
            continue
        out[team] = rec
    return out


def _session():
    try:
        try:
            from curl_cffi import requests as cr
        except ImportError:
            # The box keeps curl_cffi in .vendor (not installed globally). Without it the plain requests client
            # gets HTTP 403 from kenpom.com, which caused the Dec 29 refusals.
            import sys
            vend = ROOT / ".vendor"
            if vend.is_dir() and str(vend) not in sys.path:
                sys.path.append(str(vend))
            from curl_cffi import requests as cr
        return cr.Session(impersonate="chrome"), "curl_cffi"
    except Exception:
        import requests
        return requests.Session(), "requests"


SESSION = CACHE / "kenpom_session.json"   # private login cookies (data_cache is never committed)
LOGIN_RETRY_H = 24.0                       # after a refused login, do not log in again for a day


def _cookie_dict(s) -> dict:
    try:
        jar = s.cookies
        if hasattr(jar, "get_dict"):
            return {str(k): str(v) for k, v in jar.get_dict().items()}
        return {str(c.name): str(c.value) for c in jar}
    except Exception:
        return {}


def _restore_session(s) -> bool:
    """Reuse the saved login cookies so a refresh does not need a new login. Cookies stay in the private cache."""
    saved = _read(SESSION)
    cookies = saved.get("cookies") if isinstance(saved, dict) else None
    if not isinstance(cookies, dict) or not cookies:
        return False
    try:
        for k, v in cookies.items():
            s.cookies.set(k, v, domain="kenpom.com")
        return True
    except Exception:
        return False


def _save_session(s) -> None:
    cookies = _cookie_dict(s)
    if cookies:
        _write(SESSION, {"saved_at": _now(), "cookies": cookies})


def _forget_session() -> None:
    try:
        SESSION.unlink()
    except OSError:
        pass


def _login_paused(st: dict | None = None) -> bool:
    st = status() if st is None else st
    ts = st.get("login_refused_epoch") if isinstance(st, dict) else None
    return isinstance(ts, (int, float)) and (time.time() - float(ts)) < LOGIN_RETRY_H * 3600


def fetch_live() -> tuple:
    """(teams, info). info has logged_in, http status and a short error phrase; never contains credentials.

    Dec 29 2026: the ratings table on the KenPom home page is readable without logging in, while the login step
    started answering HTTP 403 from the box. So the home page is read first and used when it has the full table.
    A login is only attempted when the table is missing, at most once a day, and a saved login session is reused."""
    info = {"logged_in": False, "client": None, "http": None, "error": None, "login_attempted": False,
            "source": None, "login_refused": False}
    email, pw = credentials()
    try:
        s, client = _session()
        info["client"] = client
        reused = _restore_session(s)
        r = s.get(BASE, timeout=30)
        info["http"] = r.status_code
        if r.status_code in (401, 403, 429):
            info["error"] = f"HTTP {r.status_code}"
            return {}, info
        home_ok = r.status_code == 200
        logged_in = "logged in as" in (r.text or "").lower()
        teams = parse_ratings(r.text if home_ok else "")
        if len(teams) >= MIN_TEAMS:
            info["logged_in"] = logged_in
            info["source"] = "saved session" if logged_in else "public ratings table"
            if logged_in:
                _save_session(s)
            elif reused:
                _forget_session()
            return teams, info
        if reused and not logged_in:
            _forget_session()
        if email and pw and _login_paused():
            info["error"] = "ratings table missing and login paused for a day after a refusal"
            return {}, info
        if email and pw:
            info["login_attempted"] = True
            try:
                lp = s.post(LOGIN, data={"email": email, "password": pw, "submit": "Login!"},
                            headers={"Referer": BASE}, timeout=30, allow_redirects=True)
                if getattr(lp, "status_code", 200) in (401, 403, 429):
                    info["login_refused"] = True
            except Exception as e:
                info["error"] = f"login request failed ({type(e).__name__})"
            r = s.get(BASE + "index.php", timeout=30)
            info["http"] = r.status_code
            info["logged_in"] = "logged in as" in (r.text or "").lower()
            if r.status_code in (401, 403, 429):
                info["login_refused"] = True
            elif info["logged_in"]:
                _save_session(s)
        teams = parse_ratings(r.text if r.status_code == 200 else "")
        if len(teams) >= MIN_TEAMS:
            info["source"] = "login"
        else:
            info["error"] = info["error"] or (f"HTTP {r.status_code}" if r.status_code != 200 else f"only {len(teams)} teams parsed")
        return teams, info
    except Exception as e:
        info["error"] = f"request failed ({type(e).__name__})"
        return {}, info


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _write(p: Path, obj: dict) -> None:
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(p)
    except Exception:
        pass


def cached() -> dict:
    import_shared()
    return _read(RATINGS)


def status() -> dict:
    return _read(STATUS)


def age_h(doc: dict | None = None):
    doc = cached() if doc is None else doc
    try:
        return (time.time() - float(doc["updated_at_epoch"])) / 3600
    except Exception:
        return None


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _season() -> str:
    t = dt.date.today()
    y = t.year + 1 if t.month >= 8 else t.year
    return f"{y - 1}-{str(y)[2:]}"


def load_ratings(max_age_h: float = TTL_H, allow_fetch: bool = True, force: bool = False) -> dict:
    """{team: rec}. Fresh cache first; otherwise a live fetch when credentials exist (or a saved copy exists);
    otherwise the saved copy (any age) and finally {}.

    Without credentials and without any saved copy (a fresh GitHub Actions cache) no network call is made unless
    KENPOM_PUBLIC_OK=1, so Actions runs stay fast and do not hammer kenpom.com."""
    doc = cached()
    a = age_h(doc)
    if a is None or a >= max_age_h or force or refresh_failed(status(), doc):
        if allow_fetch and import_shared(remote=True):
            doc = _read(RATINGS)
            a = age_h(doc)
    if doc.get("teams") and a is not None and a < max_age_h and not force:
        return doc["teams"]
    # Dec 29 2026: ratings are refreshed about once a day. The daily 5:15 AM PT GitHub backup is the primary
    # refresh; every other runner waits until the saved ratings are FALLBACK_AGE_H old, and no runner contacts
    # KenPom more than once per MIN_ATTEMPT_GAP_H (the daily backup itself may refresh after DAILY_GAP_H).
    daily_job = os.environ.get("KENPOM_DAILY_JOB") == "1"
    if doc.get("teams") and a is not None and not daily_job and a < FALLBACK_AGE_H:
        return doc["teams"]
    last_attempt = status().get("last_attempt_epoch")
    gap_h = DAILY_GAP_H if daily_job else MIN_ATTEMPT_GAP_H
    if isinstance(last_attempt, (int, float)) and (time.time() - float(last_attempt)) < gap_h * 3600:
        return doc.get("teams", {})
    if not allow_fetch:
        return doc.get("teams", {})
    public_ok = os.environ.get("KENPOM_PUBLIC_OK") == "1" or (
        os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("KENPOM_PUBLIC_OK") != "0")
    if not configured() and not doc.get("teams") and not public_ok:
        st = status()
        st.update({"configured": False, "checked_at": _now()})
        st.setdefault("state", "not_configured")
        _write(STATUS, st)
        return {}
    from .run_cache import active as _run_cache_active
    _rc = _run_cache_active()
    _failed = _rc / "kenpom-failed" if _rc is not None else None
    if _failed is not None and _failed.exists() and not force:
        return doc.get("teams", {})
    # A refusal of the KenPom page itself pauses contact for 12 h. A refusal that happened after the login step
    # (the home page itself answered) does not block reading the public ratings table.
    _st0 = status()
    _ref_ts = _st0.get("last_refused_epoch")
    if (isinstance(_ref_ts, (int, float)) and (time.time() - float(_ref_ts)) < REFUSAL_COOLDOWN_H * 3600
            and not _st0.get("login_attempted")):
        return doc.get("teams", {})
    _att = status()
    _att["last_attempt_epoch"] = time.time()
    _write(STATUS, _att)
    teams, info = fetch_live()
    now = time.time()
    if len(teams) >= MIN_TEAMS:
        top = sorted(teams.values(), key=lambda t: t["rank"])[:3]
        _write(RATINGS, {"updated_at": _now(), "updated_at_epoch": now, "season": _season(), "teams_n": len(teams),
                         "logged_in": info["logged_in"], "teams": teams})
        _write(STATUS, {"state": "ok", "configured": configured(), "logged_in": info["logged_in"],
                        "login_attempted": info["login_attempted"], "teams": len(teams), "last_ok": _now(),
                        "last_ok_epoch": now, "client": info["client"], "http": info["http"],
                        "top3": [[t["team"], t["adj_em"]] for t in top], "error": None,
                        "source": info.get("source"), "last_attempt_epoch": now,
                        "login_refused_epoch": now if info.get("login_refused") else status().get("login_refused_epoch")})
        return teams
    st = status()
    st.update({"configured": configured(), "last_fail": _now(), "error": info.get("error"),
               "http": info.get("http"), "logged_in": info.get("logged_in"),
               "state": "cached" if doc.get("teams") else ("not_configured" if not configured() else "failed")})
    if info.get("http") in (401, 403, 429):
        st["last_refused_epoch"] = now
    if info.get("login_refused"):
        st["login_refused_epoch"] = now
    _write(STATUS, st)
    if _failed is not None:
        try:   # try again automatically on the next run; don't repeat a failed request within this run
            _failed.touch()
        except OSError:
            pass
    return doc.get("teams", {})


# ----------------------------------------------------------------------------- sharing between the box and backups
# The data repository is public. Keep the subscribed ratings encrypted there, using credentials both runners already have.
SHARED_REL = Path("history") / "kenpom_shared.json"
_SHARED_CACHE: dict = {}


def _shared_path(repo: Path | str | None = None) -> Path | None:
    if repo is not None:
        return Path(repo) / "engine" / SHARED_REL
    # Tests that replace the cache must explicitly choose their repository.
    if RATINGS != CACHE / "kenpom_ratings.json":
        return None
    env = os.environ.get("BE_DATA_REPO")
    if env:
        return Path(env) / "engine" / SHARED_REL
    if ROOT.name == "engine" and (ROOT.parent / ".git").exists():
        return ROOT / SHARED_REL
    return ROOT.parent / "bettingedge-data-repo" / "engine" / SHARED_REL


def _valid(doc) -> bool:
    try:
        if not isinstance(doc, dict) or not isinstance(doc.get("teams"), dict):
            return False
        ts = float(doc["updated_at_epoch"])
        if not (0 < ts <= time.time() + 300) or len(doc["teams"]) < MIN_TEAMS:
            return False
        if doc.get("season") and doc["season"] != _season():
            return False
        return all(isinstance(v, dict) and all(v.get(k) is not None for k in ("adj_em", "adj_o", "adj_d"))
                   for v in doc["teams"].values())
    except Exception:
        return False


def _epoch(doc) -> float:
    try:
        return float(doc.get("updated_at_epoch") or 0) if isinstance(doc, dict) and doc.get("teams") else 0.0
    except (TypeError, ValueError):
        return 0.0


def _crypt_keys(salt: bytes):
    import hashlib
    email, pw = credentials()
    if not email or not pw:
        raise ValueError("KenPom credentials are not available")
    key = hashlib.pbkdf2_hmac("sha256", (email + "\0" + pw).encode(), b"locksai-kenpom-v1" + salt, 100000, 32)
    enc = hashlib.pbkdf2_hmac("sha256", key, b"encryption", 1, 32).hex().encode()
    mac = hashlib.pbkdf2_hmac("sha256", key, b"authentication", 1, 32)
    return enc, mac


def _openssl(data: bytes, key: bytes, decrypt: bool = False) -> bytes:
    import subprocess
    env = dict(os.environ)
    env["LOCKSAI_KENPOM_TRANSFER"] = key.decode()
    cmd = ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "10000", "-pass", "env:LOCKSAI_KENPOM_TRANSFER"]
    if decrypt:
        cmd.insert(2, "-d")
    return subprocess.run(cmd, input=data, capture_output=True, env=env, timeout=15, check=True).stdout


def _metadata(env: dict) -> bytes:
    return json.dumps({k: env.get(k) for k in ("version", "updated_at", "updated_at_epoch", "season", "teams_n", "salt", "data")},
                      sort_keys=True, separators=(",", ":")).encode()


def _encode_shared(doc: dict) -> dict:
    import base64
    import gzip
    import hashlib
    import hmac
    salt = os.urandom(16)
    key, mac = _crypt_keys(salt)
    clean = {k: doc[k] for k in ("updated_at", "updated_at_epoch", "season", "teams_n", "logged_in", "teams") if k in doc}
    raw = gzip.compress(json.dumps(clean, separators=(",", ":")).encode(), mtime=0)
    env = {"version": 1, "updated_at": doc.get("updated_at"), "updated_at_epoch": doc["updated_at_epoch"],
           "season": doc.get("season"), "teams_n": len(doc["teams"]), "salt": base64.b64encode(salt).decode(),
           "data": base64.b64encode(_openssl(raw, key)).decode()}
    env["mac"] = hmac.new(mac, _metadata(env), hashlib.sha256).hexdigest()
    return env


def _decode_shared(env: dict) -> dict:
    import base64
    import gzip
    import hashlib
    import hmac
    if not isinstance(env, dict) or env.get("version") != 1:
        return {}
    key, mac = _crypt_keys(base64.b64decode(env["salt"]))
    expected = hmac.new(mac, _metadata(env), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(str(env.get("mac", "")), expected):
        return {}
    doc = json.loads(gzip.decompress(_openssl(base64.b64decode(env["data"]), key, decrypt=True)))
    if not _valid(doc) or float(doc["updated_at_epoch"]) != float(env["updated_at_epoch"]):
        return {}
    return doc


def _remote_shared() -> dict:
    """Read the latest shared copy from the data repository once per run, without contacting KenPom."""
    if os.environ.get("GITHUB_ACTIONS") == "true" or "PYTEST_CURRENT_TEST" in os.environ:
        return {}
    from .run_cache import active
    rc = active()
    marker = rc / "kenpom-shared-remote.json" if rc is not None else None
    mem = _SHARED_CACHE.get("remote")
    if mem and time.time() - mem[0] < 300:
        return mem[1]
    if marker is not None and marker.exists():
        return _read(marker)
    out = {}
    try:
        import urllib.request
        url = "https://raw.githubusercontent.com/Maxterps1/Bettingedge-data/main/engine/history/kenpom_shared.json"
        req = urllib.request.Request(url, headers={"User-Agent": "locksAI", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=5) as r:
            out = json.loads(r.read(2_000_000))
        if not isinstance(out, dict):
            out = {}
    except Exception:
        out = {}
    _SHARED_CACHE["remote"] = (time.time(), out)
    if marker is not None:
        try:
            marker.write_text(json.dumps(out))
        except OSError:
            pass
    return out


def import_shared(repo: Path | str | None = None, remote: bool = False) -> bool:
    """Adopt the newest valid saved ratings from the shared data repository. Never replaces newer local ratings."""
    try:
        local = _read(RATINGS)
        candidates = []
        p = _shared_path(repo)
        if p is not None and p.exists():
            candidates.append((p, None))
        if remote and repo is None and RATINGS == CACHE / "kenpom_ratings.json":
            candidates.append((None, _remote_shared()))
        changed = False
        for path, supplied in candidates:
            try:
                env = supplied if path is None else _read(path)
                if not isinstance(env, dict) or not env:
                    continue
                if float(env.get("updated_at_epoch") or 0) <= _epoch(local):
                    continue
                doc = _decode_shared(env)
                if not doc or _epoch(doc) <= _epoch(local):
                    continue
                doc["copied_from"] = "shared backup"
                _write(RATINGS, doc)
                stored = _read(RATINGS)
                if _epoch(stored) != _epoch(doc):
                    continue
                local = stored
                changed = True
                st = status()
                teams = doc["teams"]
                try:
                    top = sorted((t for t in teams.values() if t.get("rank") is not None), key=lambda t: t["rank"])[:3]
                except Exception:
                    top = []
                st.update({"teams": len(teams), "last_ok": doc.get("updated_at"), "last_ok_epoch": doc["updated_at_epoch"],
                           "top3": [[t.get("team"), t.get("adj_em")] for t in top]})
                # Keep a failed local refresh visible until a local refresh succeeds.
                failed = refresh_failed(st, local)
                if failed:
                    st["state"] = "cached"
                elif st.get("state") in ("failed", "cached", "not_configured", None) or not st.get("state"):
                    st["state"] = "ok"
                    st["error"] = None
                _write(STATUS, st)
            except Exception:
                continue
        return changed
    except Exception:
        return False


def export_shared(repo: Path | str) -> bool:
    """Write the newest ratings to the shared repository. Never overwrite a newer shared copy."""
    try:
        p = _shared_path(repo)
        import_shared(repo=repo)
        doc = _read(RATINGS)
        if p is None or not _valid(doc):
            return False
        old = _read(p)
        if old:
            try:
                if float(old.get("updated_at_epoch") or 0) >= _epoch(doc):
                    return False
            except (TypeError, ValueError):
                pass
        _write(p, _encode_shared(doc))
        return _read(p).get("updated_at_epoch") == doc["updated_at_epoch"]
    except Exception:
        return False


def _iso_epoch(s) -> float | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return t.timestamp()
    except (TypeError, ValueError):
        return None


def next_attempt_epoch() -> float | None:
    """Earliest time this runner may contact kenpom.com again, from the saved status (None = not limited)."""
    st = status()
    limits = []
    ref = st.get("last_refused_epoch")
    if isinstance(ref, (int, float)) and not st.get("login_attempted"):
        limits.append(float(ref) + REFUSAL_COOLDOWN_H * 3600)
    att = st.get("last_attempt_epoch")
    if isinstance(att, (int, float)):
        limits.append(float(att) + MIN_ATTEMPT_GAP_H * 3600)
    doc = _read(RATINGS)
    try:
        limits.append(float(doc["updated_at_epoch"]) + FALLBACK_AGE_H * 3600)
    except Exception:
        pass
    future = [t for t in limits if t > time.time()]
    return max(future) if future else None


def refresh_failed(st: dict | None = None, doc: dict | None = None) -> bool:
    """This runner's latest refresh failed; a newer saved copy does not turn that failed attempt into a success."""
    st = status() if st is None else st
    return isinstance(st, dict) and st.get("state") in ("cached", "failed")


def league_averages(teams: dict) -> dict:
    o = [t["adj_o"] for t in teams.values() if t.get("adj_o") is not None]
    tp = [t["adj_t"] for t in teams.values() if t.get("adj_t") is not None]
    return {"adj_o": sum(o) / len(o) if o else 106.0, "adj_t": sum(tp) / len(tp) if tp else 68.0}


def project_margin(home: dict, away: dict, lg: dict | None = None, neutral: bool = False, hca: float = 3.2) -> float:
    """Expected home margin from KenPom efficiencies: tempo = average AdjT of the two teams (possessions per 40 min),
    efficiency = AdjO_team + AdjD_opp - league average AdjO; margin = tempo x (eff_home - eff_away) / 100 + HCA."""
    lg = lg or {"adj_o": 106.0}
    tempo = ((home.get("adj_t") or 68.0) + (away.get("adj_t") or 68.0)) / 2
    eh = home["adj_o"] + away["adj_d"] - lg["adj_o"]
    ea = away["adj_o"] + home["adj_d"] - lg["adj_o"]
    return tempo * (eh - ea) / 100.0 + (0.0 if neutral else hca)


def project_total(home: dict, away: dict, lg: dict | None = None) -> float:
    """Expected game total from KenPom efficiencies and tempo: tempo = average AdjT (possessions per 40 min),
    points_team = tempo x (AdjO_team + AdjD_opp - league average AdjO) / 100; total = points_home + points_away."""
    lg = lg or {"adj_o": 106.0}
    tempo = ((home.get("adj_t") or 68.0) + (away.get("adj_t") or 68.0)) / 2
    eh = home["adj_o"] + away["adj_d"] - lg["adj_o"]
    ea = away["adj_o"] + home["adj_d"] - lg["adj_o"]
    return tempo * (eh + ea) / 100.0
