# locksAI: NBA, NHL, NCAAB, NFL, NCAAF and UFC betting model

> **Honest disclaimer, read first.** locksAI does not have a proven betting edge. In a walk-forward backtest
> the closing betting market beat it in all three sports on every accuracy measure, and its flagged plays lost
> money out of sample (details below). Betting markets are efficient, especially at the close. Treat the output as
> a research tool. Track it on **paper** with closing-line value (CLV) for a few hundred bets before risking real
> money. Stakes shown are mechanical quarter-Kelly suggestions capped at 2% of bankroll, not advice. Nothing here
> places bets, logs into sportsbooks, or guarantees anything.

## Quick start

```bash
cd /workspace/betting-model
pip install --user -r requirements.txt        # numpy, pandas, requests, tabulate, pytest

python run_daily.py --date 2026-12-03          # daily report + site cross-check + JSON feed
python run_daily.py --date 2026-12-03 --log-paper   # also log flagged plays as paper bets
python backtest.py --asof 2026-12-03           # re-tune on 2025-26, test on 2026-27 (about 15 min)
python crosscheck.py --asof 2026-12-03         # cross-source data checks
python site_crosscheck.py --date 2026-12-03    # bettingedge.grok.me vs locksAI only
python export_feed.py --date 2026-12-03        # JSON feed only
python bets.py update && python bets.py report # settle paper/real bets, CLV and ROI
python monitor.py                              # line-move monitor (run about every 60 min): moves/public/health.json + alerts
python results.py settle --date 2026-12-03     # nightly: import picks + flags, settle, results.json, reports/results_<date>.md
python results.py report                       # current tracked record as JSON
python injury_backtest.py --asof 2026-12-03    # walk-forward test of the injury model; writes the adopt/not decision
python playbook_backfill.py --asof 2026-12-03  # rebuild the move playbook from 2025-26 and 2026-27 opening vs closing lines
python backfill_boxscores.py                   # download/refresh ESPN box scores (player minutes) used by the injury model
python -m pytest -q tests                      # 50 tests: odds math, CLV, ratings, feed schemas, injury model, moves, tracking
```

Daily outputs go to `reports/<date>/`:

- `edges_<date>.md` is the readable report.
- `flagged_<date>.csv` holds the flagged plays.
- `all_markets_<date>.csv` covers every priced side.
- `projections_<date>.csv` has one row per game.
- `site_crosscheck_<date>.md/.csv` compares locksAI with bettingedge.grok.me.

All times are Pacific (America/Los_Angeles).

## How it mirrors the way books make lines

Sportsbooks start from **power ratings**: points or goals for and against per team, adjusted for opponent, home
edge, rest and injuries. They turn the rating difference into a spread and total, convert those into
probabilities with a distribution, add margin (vig), and then let sharp money move the number. locksAI follows the
same steps.

1. **Ratings** (`betting_model/ratings.py`): a recency-weighted ridge regression fitted on every game so far this
   season: `points = mu + home edge/2 + back-to-back terms + offense[team] + defense[opponent]`. Each team's
   rating is shrunk toward its rating from last season (a carry-over factor), and the home edge has a strong prior.
   Ratings are refit before every game date.
2. **Sport specifics** (`betting_model/model.py`, `probability.py`):
   - **NBA**: the margin follows a normal distribution, with sigma fitted by maximum likelihood on closing lines.
   - **NCAAB**: the ridge margin is blended with the BartTorvik T-Rank pre-game margin (`trank_weight`).
   - **NHL**: goal ratings are blended with MoneyPuck expected-goals ratings (`goal_weight`), then fed into an
     independent Poisson model with overtime and shootout handling. An empty-net shift is calibrated so the
     share of 2+ goal wins matches reality. A starting-goalie adjustment comes from Daily Faceoff plus ESPN
     save percentages; `inputs/goalies.csv` overrides it.
   - **Injury / availability model** (`betting_model/injuries.py`, see the section below). Adopted for NHL only;
     shown as information for NBA and NCAAB. Manual rows in `inputs/adjustments.csv` / `inputs/goalies.csv` override it
     for that team and date.
3. **Market** (`actionnetwork.py`, `pipeline.py`): the consensus of up to 7 US books.
   - **Line**: the most common line across books (the mode).
   - **Fair probability**: the median of each book's no-vig probability.
   - **Price for EV**: the best available price at the consensus line. Outlier quotes are excluded, meaning a
     book whose hold is not 0-12% or whose no-vig probability is more than 3.5 points off the median.
   - **Fallback**: ESPN's DraftKings line when fewer than 3 books quote.
4. **Edge finder** (`edges.py`): `p = w * p_model + (1 - w) * p_market_fair`.
   - **Blend weight w**: fitted per market on 2025-26. It is the smaller of the two half-season optima, capped
     at 0.5 and floored at 0.1 so that disagreements still show up.
   - **EV and stake**: EV is priced at the best book and at the median price, accounting for pushes. The stake
     is quarter-Kelly, capped at 2%.
   - **Flag rules**: EV of at least 2.5%; points edge of at least 1.0 (NBA), 1.5 (NCAAB) or 0.15 goals (NHL);
     raw probability gap of at least 3 points; moneyline between -400 and +300; claimed EV no higher than 15%
     (anything larger is treated as bad data).
   - **Confidence**: lean or medium, downgraded one level when there are warnings (early season, questionable
     players, unconfirmed goalies, books split on the line, ESPN-DK vs consensus conflict, external models siding
     with the market).

## Data sources (all free, public, no login)

| Source | Used for | Notes / failures seen |
|---|---|---|
| ESPN scoreboard API (site.api.espn.com) | schedules, scores, DraftKings open/close lines, OT/SO flags | primary results source; `groups=50` used for NCAAB only (it broke NBA/NHL) |
| ESPN summary "pickcenter" | historical DK lines for completed games | cached in `data_cache/hist_lines.sqlite` |
| ESPN injuries, BPI predictor, D1 team list, goalie stats | warnings, external check, D1 filter, goalie adjustment | injuries are informational (no player-impact model) |
| Action Network public scoreboard (`api.actionnetwork.com/web/v2`) | 7-book lines (DK, FanDuel, BetMGM, Caesars, bet365, BetRivers, Unibet) and opener | coverage ≥95% of 2025-26 and 99-100% of 2026-27 games |
| BartTorvik T-Rank (barttorvik.com, public JSON) | NCAAB pre-game margins 2025-2027, second source for NCAAB results | the archived pre-game snapshot is used for completed games |
| MoneyPuck game-by-game team CSVs | NHL expected goals, shots | free for non-commercial use, attribution: MoneyPuck.com. Teams that missed the playoffs have no playoff file (expected 404, not logged as a failure) |
| NHL official API (api-web.nhle.com) | authoritative NHL scores and shootout flags | 0 mismatches with ESPN in 1,798 games |
| Daily Faceoff | projected and confirmed starting goalies | live only |
| bettingedge.grok.me (public pages) | read-only comparison of the user's site with locksAI | see below |
| Not used | KenPom (paywalled), cdn.nba.com (returns 403), anything that needs a login | |

All fetches are cached under `data_cache/`. Past dates are cached permanently; today's data refreshes after 10-20
minutes. Every failure is logged and printed in the report's "Data sources this run" section. If a live fetch
fails, a stale cache copy is used and the failure is still listed. No data is ever invented.

### How conflicts between sources are resolved

- **Results**: ESPN is primary. For NHL, the official league API wins on any conflict. The 155 games where
  MoneyPuck's goal counts differ are all shootouts, because MoneyPuck does not count the shootout goal.
  BartTorvik scores agree with ESPN on 100% of NCAAB games in both seasons.
- **Lines**: the multi-book consensus (at least 3 books) beats any single feed, and ESPN-DK is the fallback.
  - ESPN-DK and Action-Network-DK match exactly on 96-100% of games, and ESPN-DK is within 1 point of consensus
    on about 99%.
  - A gap of more than 1 point, or books split by 1.5 or more, adds a warning.
  - Manual lines (`--lines-csv`) override everything.
- **Ratings**: locksAI, T-Rank and ESPN BPI are compared game by game. When every external system sides with the
  market against locksAI, the play is downgraded.
- **The user's site**: it is used only to cross-check and is never an input. A line disagreement points to a stale
  feed or a split market, and that is reported in the site section. See `reports/crosscheck_<date>.md` for the
  full numbers.

## Backtest: method and results (as of 2026-12-03)

**Method.** The backtest is walk-forward: before each game date, ratings are refit using only earlier games.
Hyper-parameters, sigmas, the total-bias correction and the blend weights were all chosen on **2025-26** and then
frozen. **2026-27 to date** (Oct to Dec 2) is the out-of-sample test.

**What it measures.**

- Accuracy against the market: Brier score, log loss, and margin and total MAE.
- Against-the-spread (ATS) record at the closing and opening lines, with 95% Wilson confidence intervals.
- Whether the line moved from open to close toward locksAI's side.
- Flagged-bet ROI at the best and median prices, with bootstrap confidence intervals.
- Calibration bins.

Full report: `reports/backtest_2026-12-03.md`.

| 2026-27 test | NBA (322 g) | NHL (404 g) | NCAAB (1,416 g) |
|---|---|---|---|
| Log loss, locksAI vs market | 0.633 vs **0.597** | 0.670 vs **0.656** | 0.470 vs **0.465** |
| Margin MAE, locksAI vs market | 11.32 vs **10.75** | n/a | 9.75 vs **9.45** |
| Flagged bets, ROI at best price | 36 bets, -33.6% | 29 bets, -22.3% | 140 bets, -6.4% |
| ATS at the opening line, model-open ≥ 4 pts | 52.9% (104) | n/a | 56.5% (170), CI 49-64% |
| Open→close move toward model, model-open ≥ 2 pts | 64% | n/a | 68% |

**Honest interpretation.**

- **The closing market is better than locksAI everywhere.** The blend weights fitted on 2025-26 are about 0 for
  most markets, meaning the model adds almost nothing once the closing price is known. Flagged-bet ROI is negative
  out of sample in every sport, and every confidence interval includes both large losses and small gains. Samples
  are small.
- **An earlier version looked profitable. That was a data bug.** In-sample "profits" with average claimed EV above
  15% came from mis-keyed outlier quotes, such as an over at +650 while every other book was near -105. Those
  quotes are now filtered out, and the in-sample edge disappeared with them.
- **The one promising signal is line movement after the open.** When locksAI disagrees with the *opening* spread,
  the line moves toward locksAI's side by the close 58-77% of the time in both seasons, and more often as the
  disagreement grows. In other words, locksAI tends to agree with where sharp money takes the line.
  - Exploiting that requires betting early, at openers with low limits.
  - The ATS record at the opening line is only around 53-56%, which is not statistically significant.
  - CLV on paper bets is the right way to test it.

## Injury / availability model

**What it does.** For every player it keeps recency-weighted box-score totals from ESPN game summaries (2025-26 and
2026-27, about 10,500 games in `data_cache/boxscores.sqlite`):

- **Player value**: Hollinger game score per minute (basketball) or a simple skater game score per minute of ice
  time (NHL), shrunk toward a league prior, minus a replacement level (a multiple of the league rate, tuned on 2025-26).
- **Team baseline**: the team ratings were fitted on games where some players were missing, so the model only adjusts
  for the *change* versus the minutes each player has been getting recently (zeros when absent).
- **Tonight**: expected minutes = play probability x minutes when playing. `delta = sum (value - replacement) x
  (expected minutes - recent minutes)`, converted to points/goals with a factor k fitted on 2025-26 margins.
- **NHL goalies**: the projected starter's save % (regressed toward .900) vs the team's usage-weighted goalie save %,
  times 28 shots, weighted by the probability that goalie starts (Daily Faceoff: Confirmed 97%, Likely 85%,
  Unconfirmed 60%).
- **Status to play probability** (documented defaults, `STATUS_PLAY_PROB`): Out / IR / Suspension 0%, Doubtful 20%,
  Questionable 50%, Day-To-Day or GTD 60%, Probable 85%. Every injury report seen is archived in
  `data_cache/injury_archive.sqlite`; once a status has 30+ settled cases its observed play rate replaces the default.
- **Players missing but not on any report** (all NCAAB players, since ESPN publishes no college report): play
  probability = the empirical rate a rotation player plays the next game after missing n straight, fitted from box
  scores (NBA 47% / 33% / 24% after 1 / 2 / 3 misses; NHL 30% / 21% / 16%; NCAAB 40% / 30% / 23%). Labeled "estimate".
- **Rest**: back-to-back terms are in the ratings. **Travel / time zones are not modelled** (untested; listed as a next step).

**Backtest (walk-forward; k and replacement fitted on 2025-26, tested on 2026-27 to date)**. In the backtest
availability is who actually played (what inactive lists show shortly before tip-off); live it is a probability, so
live gains will be smaller. Full report: `reports/injury_backtest_2026-12-03.md`.

| 2026-27 test | Games | Log loss without -> with | Margin MAE without -> with | Market log loss | Decision |
|---|---|---|---|---|---|
| NBA | 322 | 0.6329 -> 0.6369 (worse) | 11.32 -> 11.30 | 0.597 | not adopted |
| NHL (skaters + goalies) | 404 | 0.6697 -> 0.6693 | 2.071 -> 2.069 | 0.656 | **adopted** |
| NCAAB | 1,416 | 0.4528 -> 0.4523 | 9.750 -> 9.766 (worse) | 0.465 | not adopted (rule needs both) |

On the 2025-26 tuning season the adjustment helped clearly (NBA log loss 0.595 -> 0.583), but the out-of-sample test
did not confirm it for NBA. None of it beats the closing line: regressing (result minus closing spread) on the
injury signal gives slopes near zero (NBA t = -0.4, NHL t = -1.2, NCAAB t = 0.5), i.e. the market already prices
injuries. `calibration.json[sport].injury` holds the decision; `CHANGELOG.md` has the numbers and rollback steps.

**Output**: `injuries.json` (see Feed) and an `adj_notes` entry on each affected game in the daily report.

## Line-move monitor (`monitor.py`, run about every 60 minutes)

Each run snapshots every book's spread / total / moneyline plus Action Network's public tickets % and money % for
today's and tomorrow's games into `history/lines.sqlite` (tables `cons` and `snaps`, keyed by run time and game).

**Big moves** (opener, or first snapshot when there is no opener, vs now). The user's "15% or more change" is
interpreted as any of these; they are constants in `betting_model/config.py` (`MOVE_THRESHOLDS`):

| | NBA / NCAAB | NHL |
|---|---|---|
| Spread / puck line | 2.0+ points | 1+ goal (a puck-line flip from +1.5 to -1.5 counts) |
| Total | 3.0+ points | 0.5+ goal |
| Moneyline | win chance up 15%+ relative (e.g. 40% to 46%) | same |

These fire often: in the 2025-26 and 2026-27 backfill, 1,082 of 1,644 NBA games (66%), 765 of 1,798 NHL games and 3,696 of 7,371 NCAAB games had at least one, because openers are posted early and move a lot.
Relative moneyline changes also trigger easily on big underdogs (12% to 19% is +52% relative).

**Why** (evidence only, else "Reason unknown"): injury or goalie news from today's injury model (`reports/<date>/injuries_<date>.json`);
sharp money (money % at least `SHARP_GAP` = 10 points above tickets % on the side the line moved to); reverse line
movement (line moved against a side holding `RLM_TICKETS` = 60%+ of tickets); public side; steam (`STEAM_MIN_BOOKS` = 3+
books moving the same way between two snapshots).

**Opening-line value** (`OPEN_VALUE`): locksAI margin at least 3 points off the opening spread (NBA/NCAAB), or win
probability 4+ points off the opening no-vig moneyline (NHL, untested), with a price no worse than -125
(`OPEN_VALUE_MIN_PRICE`). Each entry says whether the number is still available. Backtest context: at openers with a
4+ point gap, ATS was 52.9% (NBA, n=104) and 56.5% (NCAAB, n=170, CI 49-64%); the line moved toward locksAI 58-77% of
the time. That is a small edge at best and only at the opener.

**Outputs**: `moves.json`, `public.json`, `health.json` (data repo), `alerts/latest.md` (everything current),
`alerts/new_alerts.json` (only alerts not reported before; state in `alerts/sent_state.json`, kept 4 days; an alert
repeats only if the move grows by another full threshold). Prints a compact summary; exit code is always 0.
Every new alert is logged to `history/tracking.sqlite` and graded nightly.

## Results tracking and self-improvement (`results.py settle`, nightly)

- **What is tracked** (`history/tracking.sqlite`): locksAI flagged plays (paper bets from `run_daily.py --log-paper`),
  every daily 10 AM pick (`/workspace/betting-picks-log/*.json|*.csv` with the picks.json fields, plus the repo's
  picks.json, read only), every big-move signal ("follow the move" at the number when detected) and every
  opening-value signal.
- **Settlement**: Action Network final scores and closing consensus. CLV = points beaten vs the closing number
  (spreads/totals) or closing no-vig probability / break-even - 1 (moneylines). Units: 1 unit risked per play.
- **Outputs**: `results.json` and `reports/results_<date>.md` with a "What we learned" section.
- **Self-calibration**: walk-forward only. Once 100+ plays are settled, each month is scored with a rule chosen
  from earlier months only (currently: keep sport/market pairs with positive past CLV), and a change is proposed only
  if those out-of-sample months beat the current rule. Below 100 plays nothing changes.

## Move playbook (`playbook_backfill.py`, then refreshed nightly with live signals)

Backfilled from Action Network openers vs closing consensus for every 2025-26 and 2026-27 game. "Follow" = the side
the line moved toward, graded at the closing number; "fade" = the other side at the closing number; the note gives
the same side at the opener. Rows with n < 30 say "insufficient data". Limits: no timestamps in the backfill (no
steam), public splits are Action Network's final consensus numbers, "injury news" = a key absence in the box scores.

## CLV and the bet log

`bets.py` stores bets in `bets/bets.sqlite`. Paper bets are added automatically with `run_daily.py --log-paper`.
You can also add one by hand:

```bash
python bets.py add --date 2026-12-03 --sport nhl --game-id 401892843 --market moneyline --side "Florida Panthers" --price -152 --stake 1 --kind paper
```

`bets.py update` fills in the closing consensus and the result.

**CLV** is computed as follows:

1. Take the closing fair probability, meaning the no-vig median across books.
2. Translate it to the line you actually took.
3. CLV% = fair / break-even - 1.

`bets.py report` shows the record, ROI, average CLV and the share of bets that beat the close, broken down by
month and sport. A positive average CLV over a few hundred bets is the evidence to look for. ROI over small
samples is mostly noise.

## bettingedge.grok.me integration

The model and the user's site use each other in two read/write directions. Neither direction involves a login, a
private endpoint or a git operation.

- **Feed, from locksAI to the site** (`export_feed.py`, also run at the end of `run_daily.py`, which then runs
  `stringify_games.py`, `monitor.py` and `results.py settle`): writes plain-text JSON into
  `/workspace/bettingedge-data-repo/`. It only writes files; it never commits or pushes. **picks.json is not written**
  (the 10 AM routine owns it; `export_feed.py --with-picks` restores the old behaviour). Files are schema-validated before writing (`tests/test_feed.py`) and rejected if anything
  looks like HTML or a secret.
  - `picks.json`: `{date, updated_at, picks:[{sport, game, tip_time, pick, line, price, confidence, edge, reasoning, risk}]}`.
    The pick list is empty on days with no flagged plays.
  - `model.json`: `{updated_at, model:"locksAI", record:{wins, losses, pushes, last7:{...}}, flags:[{sport, game, model_line, market_line, gap, note}]}`.
    The record comes from settled paper bets. Flags are the largest model-vs-market gaps and are clearly marked
    informational unless they are flagged plays.
  - `games.json`: `{updated_at, games:[{sport, game, tip_time, locksai_margin, locksai_total, locksai_win_prob_home, market_spread, market_total, agreement}]}`.
    It covers every game projected that day. `agreement` is one of agree, lean, disagree or "no market", scaled
    by each sport's minimum edge.
  - `tip_time` is ISO 8601 Pacific time; `updated_at` is UTC. (`stringify_games.py` then rewrites games.json into
    the site's string layout: "Away at Home", "MIA -8.5", "71%".)
  - New files, all values plain strings (counts are integers), validated by `feed.validate_extra`:
    - `injuries.json`: `{updated_at, games:[{sport, game, notes:[{team, player, status, play_prob, impact}]}]}`
    - `moves.json`: `{updated_at, moves:[{sport, game, detected_at, market, from, to, change, why, public_vs_sharp,
      model_view, play_note}] (max 40), opening_value:[{sport, game, tip_time, side, open_line, current_line,
      locksai_line, gap, price, still_available, note}] (max 20)}`
    - `public.json`: `{updated_at, games:[{sport, game, tip_time, spread_tickets_home, spread_money_home,
      ml_tickets_home, ml_money_home, total_over_tickets, total_over_money, note}]}` (empty string = not available)
    - `results.json`: `{updated_at, record:{wins, losses, pushes, units, roi}, last7:{...}, by_sport:{NBA:{...}},
      clv_avg, recent:[{date, sport, game, pick, result, clv}], lessons:[...], move_playbook:[{type, sport, samples,
      follow_win_pct, fade_win_pct, note}]}`
    - `health.json`: `{updated_at, sources:[{name, status (ok|degraded|down), last_ok, note}], coverage:{games_total,
      games_with_injury_data, games_with_opening_line, games_with_public_split, games_with_goalie_or_lineup_info},
      history:{backtest_games, seasons, settled_picks, settled_moves}, clv:{avg, samples, note}, changes:[{date,
      change, reason}] (last 10 from CHANGELOG.md), next_improvements:[...]}`
    - `player_props.json`: `{updated_at, props:[{sport, game, player, stat, projection, market_line, edge, note}]}`
      (written by run_daily; market_line/edge are "" when no free line was found; capped at 300 rows, rows with a
      line first). All values are plain strings; counts are integers.
- **Cross-check, from the site to locksAI** (`site_crosscheck.py`, `betting_model/site.py`):
  - **What it reads**: the public home board and the public `/game/<league>/<espn_id>` page for each projected
    game, cached for 20 minutes and fetched on 3 threads. The page structure is documented in `site.py`, and the
    saved copies are in `/workspace/site-audit`.
  - **What it extracts**: the site's consensus spread, total and moneyline, the number of books, public money %,
    and the "feed projection" (a public matchup model). The site publishes no per-game grades on public pages, so
    none are compared.
  - **What it flags**:
    - line disagreements (spread differs by 1 or more, or total by 1.5 or more; 0.5 for NHL)
    - locksAI margin vs the site line (3 points or more)
    - NHL win probability vs the site's moneyline (6 points or more)
    - feed projection vs locksAI (10 points or more)
    - public money of 70% or more against locksAI's lean
  - **Fail-soft behaviour**: if the site is down or its layout changes, the report says so and nothing else is
    affected.

## Manual inputs

- `inputs/adjustments.csv`: point or goal adjustments for injuries and news (per team, per date).
- `inputs/goalies.csv`: confirmed NHL starters; these override Daily Faceoff.
- `inputs/lines_template.csv`: your own lines; use them with `--lines-csv`.

## File layout

```
run_daily.py  backtest.py  crosscheck.py  site_crosscheck.py  export_feed.py  bets.py
calibration.json            tuned parameters (written by backtest.py)
betting_model/
  odds.py probability.py    odds math, no-vig, EV, Kelly; normal and Poisson/OT models
  fetch.py                  cached HTTP with failure log
  data.py actionnetwork.py moneypuck.py nhl_official.py goalies.py   sources
  pipeline.py ratings.py model.py edges.py                            model and edge finder
  backtest.py report_backtest.py crosscheck.py                        validation
  betlog.py feed.py site.py                                           bet log, JSON feed, site cross-check
inputs/  reports/  bets/  data_cache/  tests/
```

## Sportsbook-style factors (`factor_backtest.py`)

Each factor is computed from earlier games only and tested two ways, fitted on 2025-26 and scored on 2026-27 to
date: (1) added to the projection (adopted only if out-of-sample log loss AND margin MAE both improve; several
passing factors are refit together and must still pass), (2) as a standalone bet against the closing line
(NBA/NCAAB spread at -110; NHL moneyline ROI at the closing price). Weather: skipped, no outdoor games. Travel
distance: not modelled (only road-trip length). Report: `reports/factor_backtest_2026-12-03.md`.

| Sport | Adopted in projection | Test change (log loss / margin MAE) |
|---|---|---|
| NBA | three_in_four | -0.00036 / -0.020 |
| NHL | road_trip | -0.00105 / -0.0046 |
| NCAAB | home_away_split + form5 + streak (joint) | -0.00161 / -0.011 |

Everything else (rest days, streaks/form in NBA and NHL, line move, public tickets, money-minus-tickets) was not
adopted. The market-based factors are already in the closing line, so they add nothing to a model that is compared
with it. All gains are small: the closing market still beats locksAI in every sport.

Fade the public (bet against the side with at least T% of tickets, T chosen on 2025-26): no market in any sport beat
break-even in the 2026-27 test, so it is not used.

## Player projections (`player_props.json`, `props_backtest.py`)

Per-minute rates from ESPN box scores (recency weighted, shrunk to a league prior) times expected minutes, with
availability from the injury model. Published only where the walk-forward MAE beat a plain season average:
NBA and NCAAB points, rebounds, assists; NHL shots on goal. Market lines come from public prop pages when posted for
that day; otherwise market_line and edge are blank. The projections have never been tested against prop lines
(no free history), so the edge is an estimate, not a proven bet.

## Football: NFL and NCAAF (added 2026-12-03)

Same engine as basketball/hockey: ridge power ratings with exponential time decay and preseason carryover, home
field, then a shrink toward the market. Football extras live in `betting_model/football.py` and were each tested with
`football_backtest.py` (fit on 2025-26 residuals, tested on 2026-27; adopted only if test log loss AND margin/total MAE
both improve; then refit jointly and kept only if the joint fit also passes).

- Data: ESPN scoreboards/summaries/injuries (NCAAF: FBS, `groups=80`), Action Network odds by season+week (its
  football feed ignores `date`, so games are filtered by Pacific kickoff), Open-Meteo weather (archive for past games,
  forecast for upcoming; geocoded from ESPN venue city/state; domes skipped), FanDuel direct page for NCAAF lines.
- NFL adopted: rest_diff +0.48 pts per extra rest day, bye_diff -0.11, tz_shift +0.03; totals wind +0.10 per mph over
  10 (tiny, and the sign is not the usual one), cold -2.84 per 10F below 45F, precip -1.59 when 0.5+ mm in the
  kickoff hour (joint fit). Not adopted: travel, starting-QB change (better MAE, worse log
  loss), short_week (always equal for both teams). Small sample (179 test games): treat as tentative.
- NCAAF adopted: tz_shift +0.44, cold -1.68 per 10F below 45F (total). Not adopted: rest, bye, short week, travel (failed joint), wind,
  precip. No QB data for NCAAF.
- Backtest (2026-27 test, closing market): NFL log loss 0.631 vs 0.612, margin MAE 9.77 vs 9.33, total MAE 12.48 vs
  10.48; NCAAF 0.587 vs 0.498, 13.90 vs 11.78, 13.85 vs 12.09. The market wins every measure. NFL flagged plays
  +10.7% ROI on 43 test bets (95% CI -26% to +49%; the tuning season was -24%): noise, not proof. NCAAF flagged plays
  -10.5% on 266. NFL lines did move toward the model from the open (84% of games with a 2+ pt gap): an opening-line
  signal only, tracked by the monitor's opening-value finder.
- Feeds: football is in games.json and odds_check.json (Pacific today+tomorrow), injuries.json (ESPN statuses with
  default play chances; the starting QB is marked), moves.json/public.json (monitor), health.json. New
  `football_week.json` (written by `export_slate_games.py`) has every NFL/NCAAF game in the next 7 Pacific days with
  the same game keys as games.json plus a `window` string. No football player props (no projection model or free
  prop-line history yet).

## UFC (added 2026-12-03, `betting_model/ufc.py`, `ufc_backtest.py`)

Fight-level Elo from ESPN UFC results back to 2008 (k 60, extra K for new fighters, finishes count 1.3x, ratings
regress after long layoffs), tuned on 2023-2025, tested on 2026. Odds: Action Network UFC moneylines (Caesars,
FanDuel, DraftKings, BetMGM, bet365, BetRivers, Unibet), no-vig median. Card segment (Main card / Prelims / Early
prelims) inferred from ESPN start times.

- Backtest 2026 (454 fights with odds): log loss 0.674 vs market 0.590, picked the winner 60.6% vs 70.9%. Flagged
  plays lost (H2: 27 bets, -19.8% ROI; all 2026: 59 bets, -6.0%) and got negative CLV (-6.2% on average when flagged
  at the open). **No edge.** The model weight is floored at 0.10 and picks are paper only.
- Method/rounds: a finish-propensity model beats the base rate (0.669 vs 0.691) but loses to the market's rounds
  totals (0.700 vs 0.661), so it is shown only as an information note. No KO/TKO vs submission split.
- Feed `ufc.json` (written by `run_daily.py` and rebuilt by `results.py settle`): events in the next 14 days, every
  fight with model and market prices, per-book lines, edge (expected value at the best price using the 10% blend),
  pick fields (usually empty), and the paper record from `bets/ufc_paper.json`.

## Limitations

- **Injuries and lineups**:
  - The player model uses box-score value, not on/off or tracking data; it did not beat the closing line anywhere and
    is only adopted for NHL. The NBA official injury PDF returns 403 to scripts, so ESPN's report is used. ESPN has no
    NCAAB injury report: college availability is inferred from recent missed games only.
  - Status play probabilities are documented defaults until enough archived reports settle (30 per status).
  - Travel and time-zone fatigue are not modelled.
- **Data assumptions**:
  - T-Rank's archived snapshot is assumed to be pre-game. Its accuracy is slightly worse than the market's, which
    is consistent with that assumption.
  - Early-season ratings are noisy; games where a team has played fewer than 8 games carry a warning.
- **Statistical caveats**:
  - The 2026-27 test samples are small.
  - Best-price ROI assumes accounts at every book.
  - Opening-line results ignore the low limits at the open.
  - The NCAAB totals model runs high relative to the market; its total MAE is worse.
- **Fragility**: the site cross-check depends on the site's current HTML, and fails soft if that changes.

## Next steps

1. Log paper bets daily (`--log-paper`) and watch average CLV.
2. Run an early-bet workflow at the opener, where the line-movement signal lives.
3. Re-test the NBA/NCAAB injury adjustment on more 2026-27 games (and 2024-25 box scores as a better prior).
4. Calibrate status play probabilities from the injury-report archive.
5. Optionally, build a dashboard Page that reads the JSON feed.
