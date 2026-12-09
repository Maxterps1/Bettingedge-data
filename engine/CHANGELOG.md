# locksAI changelog

## Dec 8, 2026 (cross-check gates for the backup picks and alerts)
- When locksAI is offline, the GitHub Actions backup now cross-checks every pick and bet alert the way locksAI does by hand, using one shared set of rules (`betting_model/pick_gates.py`). A play only goes out if the books agree (3+ books, 2+ at the number, status not "books split" or "source conflict", book range under the sport's limit), the model beats the no-vig market, BartTorvik/ESPN BPI don't side with the market, no key player is questionable or doubtful, the injury data is fresh, the NHL goalies are both confirmed, and the price is -120 or better. One pick per game. If fewer than 4 plays pass, the card is shorter on purpose and says so; an empty card is fine. Backup picks are capped at Low-medium confidence (Low when a check could only warn, for example college games with no injury reports). Probabilities and calibration are unchanged. `best_bets.py` now shows which gates each play passed or failed.

## Dec 8, 2026 (backup phone alert for broken data sources)
- GitHub Actions backup: new `ci/ntfy.py health` step after the hourly, midnight, picks and nightly jobs. It sends one ntfy phone push per new problem when a data source has no successful fetch past its age limit (at least 6 h) or watchdog finds a CRITICAL item, and one "recovered" push once the problem has stayed cleared for 2 h. Max 3 health pushes per run. Already-alerted problems are remembered in engine/alerts/source_health_state.json, committed with the phone push log. Does nothing until the NTFY_TOPIC secret is set, and is skipped while locksAI is active. No change to feeds, picks or alerts.

## Dec 8, 2026 (hide blank public split rows)
- public.json now leaves out games whose public betting splits are entirely blank (Action Network has not posted them yet), so the site no longer gets empty rows. Games with only some splits posted stay. A dropped game comes back on its own once any split is posted. The feed guard no longer puts fully blank public rows back from the previous publish. No change to picks, alerts or model numbers.

## Dec 8, 2026 (split-total bet alert fix)
- Bet alerts: a game now counts as books split for the alerted market when that market's odds_check range is too wide, even if status says "agree" (totals: NHL total_range >= 1, NBA/NCAAB/NFL/NCAAF >= 1.5; spreads: spread_range >= 1). Applies to both the playbook and the EV (best_bets) paths. Removed the two Dec 8 1:14 AM PT NHL split-total Over alerts from the bet alert log, state and new_bet_alerts.

Algorithm and parameter changes. Format for machine reading (health.json shows the last 10):
`- YYYY-MM-DD | change | reason with numbers`. Rollback notes are under each entry.

## 2026-12-08

- 2026-12-08 | Fixed a false "ESPN injury reports: no successful fetch" warning (an old empty status entry with a renamed source; the injury data itself was loading) and cleaned doubled ESPN school names like "Wheaton (MA) WHEATON (MA)" to "Wheaton (MA)" | ESPN injuries were loading fine (NBA 95, NHL 126, NFL 800, NCAAF 3 reports); the source is now named for all four sports, and a failed ESPN fetch returns no reports instead of an error. No change to model probabilities. Rollback: revert betting_model/teamnames.py, health.py, injuries.py, source_merge.py and data.py.
- 2026-12-08 | games.json gains six optional edge fields (edge_rank, edge_score, edge_market, edge_side, edge_points, edge_note) from betting_model/edge_rank.py, recomputed by every pipeline run (finalize_feeds, after orient_to_board, and fill_repo) | Owner wants the biggest edges in our direction first. Score = shrunk probability edge (best_bets/edges.py math, fitted model weight) times a reliability factor (huge spreads, oversized gaps, NCAAB mismatches, injury/goalie uncertainty, NBA/NCAAB model Overs, split/stale/thin lines). Rollback: remove the refresh_edge_and_leans calls; the keys disappear on the next games.json rewrite
- 2026-12-08 | model.json totals_leans (+ totals_leans_note) and results category totals_leans, UNPROVEN, tracking only: NCAAB Under, locksAI total 4 to 10 points below market | totals_backtest.py walk-forward: NCAAB Unders 4+ won 51.9% (n=1223 over two seasons) and 51.4% (n=383 out of sample), under the 52.4% break-even; NBA no pattern; model Overs lose. No change to any pick or alert rule

- 2026-12-08 | NFL line-move alerts: spread 1.5 to 2.0 pts, total 2.0 to 3.0 pts, plus any smaller NFL spread move that crosses key number 3 or 7 by absolute value (tagged "crossed key number 3"/"7" in the move's why and in BET ALERT reasons). Other sports unchanged | Owner chose "2 and 3, plus alert on moves across 3 or 7"
- 2026-12-08 | bet_alerts.py: playbook alerts (100+ samples, 55%+ follow or fade rate beating the current price's break-even by 2 points, price still quoted) and value alerts (EV 3%+ at the best current price, real model run, medium confidence); tracked as results.json records.bet_alerts; open alerts in results.json open_bet_alerts | Owner asked for actionable alerts; every threshold is in-sample, so the record is tracked separately and not added to the main record

## 2026-12-03

- 2026-12-03 | Feed hygiene: plain-English playbook labels, ignore puck-line side flips, coverage counted from games.json | Site audit found raw tokens in move notes, false 3-goal puck-line moves when books listed both sides of one line, and a coverage count that did not match the board
- 2026-12-03 | NFL and NCAAF added (ridge ratings + home field, walk-forward tuned on 2025-26, tested on 2026-27) | Owner asked for football coverage. Market beats the model on every test measure (NFL log loss 0.631 vs 0.612, NCAAF 0.587 vs 0.498); blend weights floored at 0.10
- 2026-12-03 | NFL factors ADOPTED: rest_diff, bye_diff, tz_shift (margin); wind, cold, precip (total) | 2026-27 test, 179 games: margin log loss 0.6311 to 0.6176, MAE 9.77 to 9.65; total MAE 12.48 to 12.41. travel and qb_change NOT adopted (worse on one test metric)
- 2026-12-03 | NCAAF factors ADOPTED: tz_shift (margin), cold (total) | 2026-27 test, 891 games: small gains (log loss -0.0006, MAE -0.002; total MAE -0.014). rest, bye, travel (failed joint refit), wind, precip NOT adopted
- 2026-12-03 | UFC model and ufc.json added (Elo, ESPN results 2008+, Action Network odds) | Owner asked for UFC. 2026 test: log loss 0.674 vs market 0.590, flagged plays -19.8% ROI out of sample, negative CLV: no edge, paper only
- 2026-12-03 | football_week.json added (NFL/NCAAF next 7 Pacific days) | games.json stays today+tomorrow; the site needs code to show the week
- 2026-12-03 | Fix: results settle crashed on tracked rows with a blank Action Network id | A blank id was stored as a missing number once football rows were added
- 2026-12-03 | Fix: backtest.py no longer wipes the adopted factors and injury sections of calibration.json | Saving and clearing parameters now leave the injury and factor settings unchanged (test added); no parameter values changed
- 2026-12-03 | Base model frozen: ratings tuned on 2025-26, tested on 2026-27 to date | Closing market beat locksAI in all 3 sports (log loss NBA 0.633 vs 0.597, NHL 0.670 vs 0.656, NCAAB 0.470 vs 0.465)
- 2026-12-03 | NHL injury and goalie availability adjustment ADOPTED (k 0.36 per skater unit, goalie k 2.64, replacement 0.5x league) | 2026-27 out-of-sample, 404 games: log loss 0.6697 to 0.6693, margin MAE 2.071 to 2.069. Small gain; market still better (0.656)
- 2026-12-03 | NBA injury availability adjustment NOT adopted (shown as information only) | 2026-27 out-of-sample, 322 games: log loss 0.6329 to 0.6369 (worse), MAE 11.32 to 11.30. Tuning season improved (0.595 to 0.583) but the test did not
- 2026-12-03 | NCAAB injury availability adjustment NOT adopted (shown as information only) | 2026-27 out-of-sample, 1416 games: log loss 0.4528 to 0.4523 (better) but margin MAE 9.750 to 9.766 (worse); rule needs both to improve
- 2026-12-03 | Old NHL goalie-only adjustment replaced by the adopted availability model (no double count) | goalie part alone was untested before; now backtested inside the NHL availability model
- 2026-12-03 | Line-move monitor, opening-value finder, results tracking and move playbook added | New features; no change to projections
- 2026-12-03 | run_daily.py and export_feed.py stop writing picks.json | The 10 AM picks routine owns picks.json
- 2026-12-03 | NBA margin now blends 10% stats.nba.com pace and efficiency rating (walk-forward adopted) | 2026-27 test margin error 11.04 vs 11.08, better in 98% of bootstrap resamples; totals blend not adopted (no gain)
- 2026-12-03 | Added FanDuel direct lines and props, NBA official injury report, stats.nba.com, ScoresAndOdds splits cross-check, odds_check.json | More and better sources, each cross-checked against the others; Action Network kept
- 2026-12-03 | NBA situational factor three_in_four (3 games in 4 nights) ADOPTED, coef -1.20 pts | 2026-27 test, 322 games: log loss -0.00036, margin MAE -0.020 (tiny). Other NBA factors (home/away split, form, streak, rest, road trip, line move, public tickets, sharp gap) NOT adopted: worse on at least one test metric
- 2026-12-03 | NHL situational factor road_trip ADOPTED, coef +0.035 goals | 2026-27 test, 404 games: log loss -0.00105, MAE -0.0046. All other NHL factors NOT adopted
- 2026-12-03 | NCAAB factors home_away_split, form5, streak ADOPTED with joint coefficients (0.067, -0.010, -0.016) | 2026-27 test, 1416 games: joint log loss -0.00161, MAE -0.011. Rest, 3-in-4, road trip, line move, public, sharp gap NOT adopted
- 2026-12-03 | Fade-the-public tested (tickets >= T%, T picked on 2025-26), NOT used in any sport | No market beat break-even out of sample (details in reports/factor_backtest_2026-12-03.md)
- 2026-12-03 | Fix: moneyline consensus price now a median in probability space | The plain median of mixed-sign prices (-110 and +100 gives -5) produced invalid prices; an early run showed NHL fade-the-public ML as profitable only because of this bug (run kept in reports/factor_backtest_2026-12-03_run1.md)
- 2026-12-03 | NHL factor pick-signal check graded on moneyline ROI at closing price, not puck line | Puck lines are priced far from -110, so a 52.4% break-even was wrong for them
- 2026-12-03 | player_props.json added: NBA/NCAAB pts, reb, ast and NHL shots on goal projections | Walk-forward MAE beat the season average for these stats only (e.g. NBA pts 4.91 vs 5.04, n=6435); NBA 3PM, NHL goals and assists did worse and are not published. Not tested against prop lines (no free line history)

Details:
- Fix found during the first injury backtest run (before adoption decisions): at the 2026-27 season start every returning
  player was wrongly counted as a newcomer. Fixed (players only count as arrivals when their last team differs; team
  usage carries over at half weight). Run 1 (with the bug) is kept in `reports/injury_backtest_2026-12-03_run1_before_season_fix.json`;
  its NBA test log loss was 0.6351 with vs 0.6329 without, so the fix did not change the NBA decision.
- NHL split (reported, NOT used to change the rule after seeing it): goalie part alone 0.6679, skaters alone 0.6712,
  none 0.6697 on the test season. Choosing the goalie-only variant now would be fitting to the test season, so it is
  left for the next season's out-of-sample check.

Rollback:
- Situational factors: set `calibration.json[sport].factors.<name>.adopted` to false (projection returns to the
  pre-factor model).
- Injury model: set `calibration.json[sport].injury.adopted` to false (the previous value is kept under
  `injury.previous`), or restore `calibration.json.bak_pre_injury`. Manual `inputs/adjustments.csv` and
  `inputs/goalies.csv` rows always override the model for that team and date.
- picks.json writing: `python export_feed.py --with-picks`.
- 2026-12-03 (nightly, 3:50 AM PT) | No model change. Walk-forward backtest re-run (--reuse-hyper); result NOT adopted and calibration.json restored | Test sets unchanged (NBA 322, NHL 404, NCAAB 1416 games: last night's finals were already in). backtest.py's save_params dropped the adopted factors/injury sections from calibration.json, so the rerun output is kept only in history/versions/pre_nightly_20261203T1149/ and the previous calibration.json restored. Bet log: 2 paper bets open, 0 settled. Today's flags: 2 NCAAB low-confidence spreads
- 2026-12-03 | Fix: pick import and grading no longer stop on non-picks files or on price text; the nightly backtest now saves a candidate instead of overwriting calibration.json | A list-shaped page file in the picks folder and a price like "-110 (Caesars)" would each have crashed results settle; rerunning the backtest after the consensus fix would have moved NCAAB margin sigma 11.2 to 11.3 with no test (gain 0.00015 log loss, below the 0.0003 bar). Changes only adopt through the weekly gated retune. No model parameter changed. Rollback: restore calibration.json from history/versions/
- 2026-12-08 | Feed fixes from the live site check (no model change): results.json gets per-category records (daily_picks, flagged_plays, move_signals, opening_value_signals), record_label, and a recent list of every settled row in the last 7 days with a category; model.json record now comes from the tracking DB (same plays as results.record); games.json, football_week.json and model flags drop started games every hour; win chances clipped to 2% to 98%; odds_check/public.json re-oriented to games.json home/away and Albany alias; 0%/0% public splits treated as missing; odds_check notes say when Caesars differs from consensus; football_week.json has empty_state; watchdog content checks | Site showed 2-8 beside 15 mixed rows, Season 0-0-0, Dec 7 games, 100% legs, swapped home/away splits | No thresholds or ratings changed.
- 2026-12-08 | Weekly retune routine hardening (no model change): a new weekly job script runs every step of the Sunday retune with python3, records each step's exit code and time, keeps going after a failed step and saves a last-run status; a dry-run mode changes nothing live and writes the rebuilt move playbook to a sandbox folder; the rollback check skips damaged or incomplete entries in the retune decision log instead of crashing; the decision log and last-run status are kept in the GitHub backup copy so the rollback guard survives a box reset | The Sunday 12/6 weekly retune left no report, decision log or commit, and the data repo has no commits from Thu 12/3 12:06 PM PT to Mon 12/7 9:26 PM PT. Model logic and adoption rules unchanged.
