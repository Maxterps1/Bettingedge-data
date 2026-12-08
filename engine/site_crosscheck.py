#!/usr/bin/env python3
"""Read-only comparison of locksAI's projections with what https://bettingedge.grok.me shows publicly.

  python site_crosscheck.py --date 2026-12-03

Needs reports/<date>/projections_<date>.csv from run_daily.py. Writes reports/<date>/site_crosscheck_<date>.md
and .csv. Public pages only; never logs in, never calls private endpoints, fails soft if the site is down.
"""
import argparse
import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

from betting_model.config import REPORTS
from betting_model.site import compare, fetch_site, markdown_section

ap = argparse.ArgumentParser()
ap.add_argument("--date", default=dt.datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat())
args = ap.parse_args()
d = REPORTS / args.date
proj = pd.read_csv(d / f"projections_{args.date}.csv")
site, status = fetch_site(proj)
cmp = compare(proj, site)
md = "\n".join(markdown_section(cmp, status)) + "\n"
(d / f"site_crosscheck_{args.date}.md").write_text(md)
cmp.to_csv(d / f"site_crosscheck_{args.date}.csv", index=False)
print(md)
