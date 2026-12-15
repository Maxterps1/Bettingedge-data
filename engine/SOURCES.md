# locksAI data sources (audit 2026-12-03, re-run with `python source_audit.py`)

All public, no login, no paid key. Sources that block scripts are listed and NOT bypassed.

| Source | Sports | Used for | Role |
|---|---|---|---|
| ESPN site API (scoreboard, summaries, injuries) | NBA NHL NCAAB NFL NCAAF UFC | schedule, scores, DraftKings line, box scores, injuries, BPI | primary results; DK line cross-check |
| Action Network scoreboard API | NBA NHL NCAAB NFL NCAAF UFC | 7 books incl. Caesars, DraftKings, FanDuel, BetMGM, bet365, BetRivers, Unibet; opener; tickets % and money % | consensus lines (model), openers, public splits (primary) |
| Action Network props pages | NBA NCAAB NFL | consensus prop lines | fallback to FanDuel direct |
| FanDuel Sportsbook direct (sbapi.nj.sportsbook.fanduel.com) | NBA NHL NCAAB NFL NCAAF (no UFC page) | FanDuel's own lines and player props | props primary; line cross-check of the Action Network copy |
| NBA official injury report (official.nba.com PDF) | NBA | official statuses | authoritative NBA injuries; ESPN cross-check (`nba_official.compare_with_espn`) |
| stats.nba.com leaguegamelog | NBA | pace, offensive and defensive efficiency, point in time | 10% of NBA margin (adopted by `nba_stats_backtest.py`) |
| BartTorvik T-Rank | NCAAB | ratings, predicted margins | 50% NCAAB margin blend |
| MoneyPuck | NHL | expected goals | NHL blend |
| NHL official API (api-web.nhle.com) | NHL | official scores, shootouts | wins conflicts with ESPN |
| Daily Faceoff | NHL | starting goalies | goalie adjustment |
| ScoresAndOdds consensus | NBA NFL (NHL/NCAAB when posted) | bets % and money % | cross-check of Action Network splits |
| Open-Meteo (forecast, archive, geocoding), National Weather Service | NFL NCAAF outdoor games | kickoff wind, temperature, precipitation | Open-Meteo primary (backtested factors); NWS probed as a fallback |

Blocked (HTTP 403 to scripts, not bypassed): Caesars direct API, DraftKings direct API, VSIN DraftKings splits,
cdn.nba.com live data. Paywalled: KenPom. Caesars game lines therefore come through Action Network (book 123);
Caesars publishes no props there, so props use FanDuel direct, then Action Network consensus.

`odds_check.json` (data repo) lists, per game, every book and source line, the consensus, the spread/total range, both
split sources, and a status: agree / books split / source conflict (rules in `betting_model/source_merge.py`).

## Added 2026-12-15 (model upgrade trials)
- nflverse play-by-play (github.com/nflverse/nflverse-data releases, CC-BY 4.0): NFL EPA/play team ratings (nfl_epa.py).
- ESPN public box scores (already cached): player-based lineup ratings and goalie GSAx (player_ratings.py) with MoneyPuck xG.
- BartTorvik super_sked (already cached): NCAAB conferences for the mid/low-major focus (ncaab_tiers.py).
- Pinnacle / Bovada public reference lines (ci/reference_lines.py): now also logged per snapshot (history/sharp_lines.sqlite).
