"""HTTP fetching with on-disk cache and a failure log. Public, unauthenticated endpoints only."""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import time
from pathlib import Path

import requests

from .config import CACHE

log = logging.getLogger("fetch")
UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)"}
FAILURES: list[dict] = []
SUCCESSES: dict[str, int] = {}


# Circuit breaker: after BREAKER_MAX consecutive network exceptions (timeouts, refused or reset connections) to one host
# in this process, further requests to that host skip the network and serve the stale cache (or None), exactly what a
# failed request already did, instead of waiting out timeout x retries for every remaining URL. HTTP errors do not count.
BREAKER_MAX = 3
_HOST_FAILS: dict[str, int] = {}
_HOST_NOTED: set[str] = set()


def _host(url: str) -> str:
    return url.split("//", 1)[-1].split("/", 1)[0].lower()


def host_down(url: str) -> bool:
    return _HOST_FAILS.get(_host(url), 0) >= BREAKER_MAX


def note_host(url: str, exc: bool) -> None:
    h = _host(url)
    _HOST_FAILS[h] = _HOST_FAILS.get(h, 0) + 1 if exc else 0


# In-process memory cache of parsed cache files (2026-12-22 run_daily timeout fix). export_slate_games.py re-reads the
# same cached JSON thousands of times per run (e.g. every completed NFL box-score summary once per projected date), and
# each read gunzips + json-decodes the file again. An entry is reused only while the file's mtime and size are unchanged
# and the file still satisfies the caller's max_age_s, so results are exactly what reading the file would return.
_MEM: dict = {}
_MEM_LOCK = __import__("threading").Lock()


def _mem_get(p: Path, max_age_s):
    try:
        st = p.stat()
    except OSError:
        return False, None
    with _MEM_LOCK:
        hit = _MEM.get(str(p))
    if hit is None or hit[0] != st.st_mtime_ns or hit[1] != st.st_size:
        return False, None
    if max_age_s is not None and time.time() - st.st_mtime >= max_age_s:
        return False, None
    return True, hit[2]


def _mem_put(p: Path, value) -> None:
    try:
        st = p.stat()
    except OSError:
        return
    with _MEM_LOCK:
        _MEM[str(p)] = (st.st_mtime_ns, st.st_size, value)


def _cache_path(url: str, namespace: str) -> Path:
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    p = CACHE / namespace / f"{h}.json.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def get_json(url: str, namespace: str = "raw", max_age_s: float | None = None,
             source: str = "", retries: int = 2, timeout: int = 20):
    """Return parsed JSON. max_age_s=None means cache forever (use for completed dates)."""
    p = _cache_path(url, namespace)
    if p.exists() and (max_age_s is None or time.time() - p.stat().st_mtime < max_age_s):
        ok, val = _mem_get(p, max_age_s)
        if ok:
            return val
        try:
            with gzip.open(p, "rt") as f:
                val = json.load(f)
            _mem_put(p, val)
            return val
        except Exception:
            pass
    err = None
    for attempt in range(retries + 1):
        if host_down(url):
            err = f"skipped: {_host(url)} did not answer earlier in this run"
            break
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            note_host(url, False)
            if r.status_code == 200:
                ctype = r.headers.get("content-type", "")
                text = r.text.lstrip()
                if not (text.startswith("{") or text.startswith("[")):
                    err = f"non-JSON response ({ctype}); possibly a bot check"
                    break
                data = r.json()
                with gzip.open(p, "wt") as f:
                    json.dump(data, f)
                SUCCESSES[source or namespace] = SUCCESSES.get(source or namespace, 0) + 1
                return data
            err = f"HTTP {r.status_code}"
            if r.status_code in (401, 403, 404):
                break
        except Exception as e:  # network errors
            err = repr(e)
            note_host(url, True)
        time.sleep(1.0 * (attempt + 1))
    if not err.startswith("skipped:") or _host(url) not in _HOST_NOTED:
        _HOST_NOTED.add(_host(url))
        FAILURES.append({"source": source or namespace, "url": url, "error": err})
    log.warning("fetch failed %s: %s", url, err)
    if p.exists():  # stale cache better than nothing
        ok, val = _mem_get(p, None)
        if ok:
            return val
        with gzip.open(p, "rt") as f:
            val = json.load(f)
        _mem_put(p, val)
        return val
    return None


def get_text(url: str, namespace: str = "raw", max_age_s: float | None = None, source: str = "",
             retries: int = 2, timeout: int = 60, missing_ok: bool = False) -> str | None:
    """Like get_json but for CSV/text resources."""
    p = _cache_path(url, namespace).with_suffix(".txt.gz")
    if p.exists() and (max_age_s is None or time.time() - p.stat().st_mtime < max_age_s):
        with gzip.open(p, "rt") as f:
            return f.read()
    err = None
    for attempt in range(retries + 1):
        if host_down(url):
            err = f"skipped: {_host(url)} did not answer earlier in this run"
            break
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            note_host(url, False)
            if r.status_code == 200 and not r.text.lstrip().lower().startswith("<!doctype"):
                with gzip.open(p, "wt") as f:
                    f.write(r.text)
                SUCCESSES[source or namespace] = SUCCESSES.get(source or namespace, 0) + 1
                return r.text
            err = f"HTTP {r.status_code}" if r.status_code != 200 else "HTML instead of data (bot check?)"
            if r.status_code == 404 and missing_ok:
                return None
            if r.status_code in (401, 403, 404):
                break
        except Exception as e:
            err = repr(e)
            note_host(url, True)
        time.sleep(1.0 * (attempt + 1))
    if not err.startswith("skipped:") or _host(url) not in _HOST_NOTED:
        _HOST_NOTED.add(_host(url))
        FAILURES.append({"source": source or namespace, "url": url, "error": err})
    if p.exists():
        with gzip.open(p, "rt") as f:
            return f.read()
    return None
