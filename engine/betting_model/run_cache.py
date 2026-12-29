"""Share sport-wide history between every process of one daily run.

run_daily.py creates a private temporary directory. Its child processes inherit the directory through the environment.
The directory is removed when the run ends, so the next run always loads current data. Outside a daily run the decorated
functions behave normally. Every hit returns an independent copy.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import inspect
import logging
import os
import pickle
import shutil
import tempfile
import threading
import time
from pathlib import Path

ENV = "LOCKSAI_RUN_CACHE"
log = logging.getLogger("run_cache")


def active() -> Path | None:
    d = os.environ.get(ENV)
    if d:
        p = Path(d)
        if p.is_dir():
            return p
    return None


def start() -> None:
    """Start a fresh cache for this daily run and clean it up on exit."""
    try:
        base = Path(tempfile.gettempdir())
        # A killed run (for example a timeout) cannot run atexit; remove only our own old directories.
        for old in base.glob("locksai-run-cache-*"):
            try:
                if old.is_dir() and time.time() - old.stat().st_mtime > 6 * 3600:
                    shutil.rmtree(old, ignore_errors=True)
            except OSError:
                pass
        d = tempfile.mkdtemp(prefix="locksai-run-cache-")
    except OSError as e:
        log.warning("shared run cache unavailable: %r", e)
        return
    previous = os.environ.get(ENV)
    os.environ[ENV] = d

    def finish():
        shutil.rmtree(d, ignore_errors=True)
        if os.environ.get(ENV) == d:
            if previous is None:
                os.environ.pop(ENV, None)
            else:
                os.environ[ENV] = previous
    atexit.register(finish)


def _key(v):
    import pandas as pd
    if isinstance(v, pd.DataFrame):
        h = hashlib.sha1()
        h.update(repr([(str(c), str(t)) for c, t in zip(v.columns, v.dtypes)]).encode())
        h.update(repr(v.shape).encode())
        h.update(pd.util.hash_pandas_object(v, index=True).to_numpy().tobytes())
        h.update(repr((list(v.index.names), list(v.columns.names))).encode())
        return ("df", h.digest())
    if isinstance(v, dict):
        return ("dict", tuple((_key(k), _key(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_key(x) for x in v))
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, float):
        return (type(v).__name__, repr(v))
    return (type(v).__name__, repr(v))


def _record(d: Path, status: str, name: str, seconds: float = 0.0) -> None:
    try:
        with open(d / "stats.log", "a") as f:
            f.write(f"{status}\t{name}\t{seconds:.3f}\n")
    except OSError:
        pass


def shared(fn=None, *, extra=None, normalize=None):
    """Cache an expensive sport-wide function for the current daily run."""
    if fn is None:
        return functools.partial(shared, extra=extra)
    sig = inspect.signature(fn)
    name = f"{fn.__module__}.{fn.__qualname__}"

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        d = active()
        if d is None:
            return fn(*args, **kwargs)
        try:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            if normalize is not None:
                arguments = normalize(arguments)
            k = (name, _key(arguments), _key(extra()) if extra else None)
            digest = hashlib.sha1(repr(k).encode()).hexdigest()
            p = d / f"{digest}.pkl"
        except Exception:
            return fn(*args, **kwargs)

        from . import fetch
        if p.exists():
            try:
                with open(p, "rb") as f:
                    value, failures = pickle.load(f)
                for failure in failures:
                    if failure not in fetch.FAILURES:
                        fetch.FAILURES.append(failure)
                _record(d, "hit", name)
                return value
            except Exception as e:
                log.warning("shared run cache read failed for %s: %r", name, e)

        n0 = len(fetch.FAILURES)
        t = time.time()
        out = fn(*args, **kwargs)
        elapsed = time.time() - t
        _record(d, "miss", name, elapsed)
        try:
            import pandas as pd
            if isinstance(out, pd.DataFrame) and out.empty:
                return out
            failures = list(fetch.FAILURES[n0:])
            tmp = d / f"{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump((out, failures), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, p)
        except Exception as e:
            log.warning("shared run cache write failed for %s: %r", name, e)
        return out

    wrapper._run_shared = True
    return wrapper


def summary() -> dict:
    d = active()
    if d is None:
        return {}
    try:
        hits = misses = 0
        for line in (d / "stats.log").read_text().splitlines():
            if line.startswith("hit\t"):
                hits += 1
            elif line.startswith("miss\t"):
                misses += 1
        return {"reused": hits, "loaded": misses}
    except OSError:
        return {}
