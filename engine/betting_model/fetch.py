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
        try:
            with gzip.open(p, "rt") as f:
                return json.load(f)
        except Exception:
            pass
    err = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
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
        time.sleep(1.0 * (attempt + 1))
    FAILURES.append({"source": source or namespace, "url": url, "error": err})
    log.warning("fetch failed %s: %s", url, err)
    if p.exists():  # stale cache better than nothing
        with gzip.open(p, "rt") as f:
            return json.load(f)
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
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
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
        time.sleep(1.0 * (attempt + 1))
    FAILURES.append({"source": source or namespace, "url": url, "error": err})
    if p.exists():
        with gzip.open(p, "rt") as f:
            return f.read()
    return None
