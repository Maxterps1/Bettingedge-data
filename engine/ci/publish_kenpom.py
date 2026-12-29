#!/usr/bin/env python3
"""GitHub Actions warm run: publish only the encrypted KenPom ratings, on top of current origin/main."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
REL = "engine/history/kenpom_shared.json"


def main() -> int:
    repo = Path(sys.argv[1]).resolve()
    from betting_model import kenpom

    def git(*args, env=None, check=True, input=None):
        return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True,
                              env=env, input=input).stdout

    for _ in range(3):
        git("fetch", "-q", "origin", "main")
        base = git("rev-parse", "origin/main").decode().strip()
        # Use a temporary repository layout so no checkout files or the real index are changed.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = tmp / REL
            p.parent.mkdir(parents=True)
            existing = subprocess.run(["git", "-C", str(repo), "show", f"{base}:{REL}"], capture_output=True)
            if existing.returncode == 0:
                p.write_bytes(existing.stdout)
            if not kenpom.export_shared(tmp):
                print("KenPom sharing: no newer ratings to publish")
                return 0
            blob = git("hash-object", "-w", "--stdin", input=p.read_bytes()).decode().strip()
            env = dict(os.environ, GIT_INDEX_FILE=str(tmp / "index"),
                       GIT_AUTHOR_NAME="locksAI bot", GIT_AUTHOR_EMAIL="locksai-bot@users.noreply.github.com",
                       GIT_COMMITTER_NAME="locksAI bot", GIT_COMMITTER_EMAIL="locksai-bot@users.noreply.github.com")
            git("read-tree", base, env=env)
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{REL}", env=env)
            tree = git("write-tree", env=env).decode().strip()
            commit = git("commit-tree", tree, "-p", base, "-m", "Share saved KenPom ratings (GitHub Actions backup)",
                         env=env).decode().strip()
            pushed = subprocess.run(["git", "-C", str(repo), "push", "-q", "origin", f"{commit}:refs/heads/main"],
                                    capture_output=True)
            if pushed.returncode == 0:
                print("KenPom sharing: published", commit[:7])
                return 0
    print("KenPom sharing: could not publish; saved ratings remain in the backup cache")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
