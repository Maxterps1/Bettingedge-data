# picks.json format (10 AM PT routine)

The 10 AM picks routine is the only writer of `picks.json` in `Maxterps1/Bettingedge-data`.
Do not have `run_daily.py` or `export_feed.py` overwrite it (no `--with-picks` unless you mean to).

The site already shows the pick and the line. Put the team and the number in `pick` once; keep the number in `line`; keep the American price only in `price`. Book and check time are separate fields.

## Top level

```json
{
  "date": "2026-12-03",
  "updated_at": "2026-12-03T18:34:17Z",
  "picks": [ ]
}
```

- `date` is the Pacific calendar date (`YYYY-MM-DD`).
- `updated_at` is UTC with a trailing `Z`.

## Each pick (all values are plain text, no HTML)

| Field | What to put | Example |
|---|---|---|
| `sport` | NBA, NHL, NCAAB, NFL, or NCAAF | `"NCAAB"` |
| `game` | Away at Home (use " at ", not "@") | `"South Dakota Coyotes at North Florida Ospreys"` |
| `tip_time` | Pacific ISO with offset | `"2026-12-03T16:00-08:00"` |
| `pick` | Team and the number once. Moneyline: team only. Never "Team -1.5 -1.5" and never append the book or price. | `"North Florida Ospreys -1.5"` |
| `line` | The number only. Empty string for a moneyline. Use a leading + when the side is getting points. | `"-1.5"`, `"+1.5"`, `"-1"`, `""` |
| `price` | American price only. No book, no time, no extra numbers. | `"-110"`, `"+165"` |
| `book` | The book that price came from. Caesars when it is available; otherwise the book you used. | `"Caesars"` |
| `checked_at` | Clock time in Pacific, with "PT". | `"10:24 AM PT"` |
| `confidence` | Short label | `"Low-medium"` |
| `edge` | Why the number looks like value. Complete sentence(s), no `...`, at most about 280 characters. | see below |
| `reasoning` | The case for the pick. Same length rule. | see below |
| `risk` | What can go wrong, plus a backup if you have one. Same length rule. | see below |

Key order: `sport`, `game`, `tip_time`, `pick`, `line`, `price`, `book`, `checked_at`, `confidence`, `edge`, `reasoning`, `risk`.

## Rules

- Keep the same picks when you only reformat (do not change the side or the number just to tidy the file).
- Alternate books or numbers belong in `reasoning` or `risk`, not in `price` (e.g. "BetMGM has -1.5 at -105").
- An empty list of picks on a day with no qualifying edge is honest and valid.
- Never put HTML, markdown, or secrets in any field.

## Example

```json
{
  "sport": "NCAAB",
  "game": "South Dakota Coyotes at North Florida Ospreys",
  "tip_time": "2026-12-03T16:00-08:00",
  "pick": "North Florida Ospreys -1.5",
  "line": "-1.5",
  "price": "-110",
  "book": "Caesars",
  "checked_at": "10:24 AM PT",
  "confidence": "Low-medium",
  "edge": "locksAI UNF by 4.3, BartTorvik UNF by 5.9, ESPN BPI UNF 57% vs market -1.5 (no-vig 50%); est. cover about 53%, estimate only",
  "reasoning": "Three models have North Florida winning by more than 1.5 and the line has ticked toward UNF since the open; public split is even.",
  "risk": "Early season (7 games); no injury report found for either team (unverified); first-ever meeting. Backup: UC Davis +5.5 (-108 FanDuel)."
}
```

## Stale card convention (not written by any script; added 2026-12-08)

When `date` is earlier than today in Pacific time, the card is stale and the site should hide it and show its own
empty state ("Today's card posts at about 10 AM PT"). The site decides this from `date` alone. Do NOT add `stale` or
`next_update` keys to `picks.json` until the site's parser is confirmed to ignore unknown top-level keys; a strict
parser would blank the whole picks page. If that is ever confirmed, the optional fields would be
`"stale": true` and `"next_update": "2026-12-08T10:00-08:00"` (Pacific ISO with offset), written only by the 10 AM routine.


## games.json edge fields and model.json totals_leans (added 2026-12-08, not part of picks.json)

These are written by the pipeline (betting_model/edge_rank.py and betting_model/totals_leans.py), never by the 10 AM routine.

### games.json: six optional fields per game, appended after the nine existing keys

All six are present together or all absent. Games with no market line, or no locksAI projection, have none of them.

| Field | Type | Meaning |
|---|---|---|
| edge_rank | integer | 1 = best on that Pacific tip date, across all sports (ties broken by earlier tip, then name). Rank restarts each date. |
| edge_score | integer 0-100 | Shrunk probability edge times a reliability factor, scaled so 100 is a full-reliability edge of 2 points of blended probability. |
| edge_market | "spread" or "total" | Which of the game's two markets scored higher. |
| edge_side | text | The side in our direction, e.g. "Cornell -10.5" (short team name) or "Under 141.5". |
| edge_points | number | Model-vs-market gap in points (goals for NHL totals) in our direction. Can be 0 or negative when no side beats the line. |
| edge_note | text | One plain sentence: the gap, the raw model vs no-vig market probability, and what cut the score. |

Score recipe: probability edge = raw locksAI probability minus the no-vig market probability (edges.market_rows; the feed only has the consensus line, so the market is 50% there, as best_bets.py "feed screen"), capped at 15 points, times the fitted model weight (calibration.json, floor 0.1), times reliability = size (spreads over 10 points shrink to 0.2 at 40+) x gap (gaps beyond 6 points on spreads and 8 on totals shrink) x mismatch (NCAAB spread 15+: 0.85) x injury (no data 0.92, NHL 0.95, 6% per uncertain player, 5% for impact 3+) x side (NBA/NCAAB total Overs 0.85) x line (books split 0.5, range 1+ 0.85, under 3 books 0.85, odds feed older than 3 h 0.8, odds and games disagree by 1+ 0.6, no odds row 0.8). A score is a ranking aid, not a win probability.

### model.json: totals_leans (list, may be empty) and totals_leans_note (text)

Each lean has exactly these plain-text keys: sport, game, tip_time, side, line, price, book, model_total, market_total, gap, confidence, status. Today the only rule is NCAAB Under with the locksAI total 4 to 10 points below the market total, 3+ books, books not split, book range at most 1.5, game not started. status is always "unproven, tracking only" and confidence "low". price is "-110" and book says it is assumed, because odds_check.json has Over prices only. gap is market total minus model total, in points.
Each lean is logged once per game and Pacific date (alerts/totals_leans_log.json), graded like move signals (1 unit at -110) and counted in results.json records.totals_leans and recent[] with category "totals_leans". It is not in the main record. Nothing is sent to the user.


## Spread sign convention: model.json flags and football_week.json (added 2026-12-08)

All spread numbers in `model.json` flags (spread flags) and in `football_week.json` / `games.json` use the **home
perspective**: the second team in "Away at Home" (or "Away @ Home"). **Negative = the home team is favoured.**

- `model.json` flags, spread rows (note starts with "spread (home view)"): `model_line` and `market_line` are signed text
  with an explicit sign, e.g. `"-0.9"` and `"+5.5"` for Minnesota Vikings @ New England Patriots (model: Patriots
  favoured by 0.9; market: Patriots underdogs by 5.5). Before this change they were JSON numbers, so a positive market
  line showed without its "+" ("Market 5.5") and looked like a different convention.
- Total flags: `model_line` / `market_line` are totals (no sign). UFC flags: win chances in percent.
- `football_week.json`: `locksai_margin` is "<home team> <home spread>", e.g. "New England Patriots -0.9";
  `market_spread` is the signed home spread, e.g. "+5.5". Same convention.
- Football totals: when the locksAI total is more than 12 points from the market total (NFL, NCAAF), `locksai_total`
  in football_week.json is "not shown", and the model.json total flag shows `model_line` "not shown", `gap` null and a
  note saying why (example: Navy at Army, locksAI 55.2 vs market 37.5).


## lookahead.json (added 2026-12-09, not shown on the site yet)

Week-ahead tracking, separate from games.json: games after tomorrow plus upcoming UFC fights. Every row has `lookahead: "yes"`.
Top keys: updated_at, note, horizon_days (Pacific dates counting today: NFL 7, NCAAF 21, NBA 5, NHL 4, NCAAB 5, UFC 28), games_by_sport,
games, moves, opening_value, ufc, ufc_moves. `games` rows: sport, game, tip_time, days_ahead, market_spread (home view, negative = home
favoured), open_spread, market_total, open_total, market_win_prob_home, open_win_prob_home, books_quoted, opener_source ("Action Network
opener" or "first line we saw"), first_seen, moved (changes since the opener, empty if none), locksai_margin, locksai_total,
locksai_win_prob_home ("not available" when the model has no number, "not shown" for an implausible football total). `moves` use the
moves.json keys plus days_ahead; `opening_value` uses the moves.json opening_value keys (listed only, never alerted or tracked).
`ufc` rows: sport, event, fight, tip_time, days_ahead, fighter_a, fighter_b, opener_a/b, market_a/b (American prices), opener and market
win chance for fighter A, books_quoted, moved, model_view, note. Books post NBA, NHL and NCAAB lines only about a day ahead, so those
sports appear here only once a line exists. Information only, never picks.


## Added 2026-12-15: bet sizing, sharp signal, scorecard, pregame recheck, reference lines

All new fields are optional. The site must hide any field that is missing or empty and never invent values.

### picks.json: two optional keys per pick, appended after the 12 standard keys (in this order)
- `units` (text, e.g. "1.25", or ""): suggested bet size in units (1 unit = 1% of bankroll), from betting_model/sizing.py:
  quarter Kelly on the play's EV at its price, rounded to 0.25u, minimum 0.5u, maximum 2u. About 0.5u at a 2% edge,
  0.75u at 3%, 1.5u at 5%+. "" when no edge was logged. It changes only the stake, never which plays are posted.
- `sharp_signal` (plain text, optional): Action Network public split for the bet's side, e.g. "Sharp lean with this side:
  62% of money on 41% of bets (info only, not used in the pick)". Information only: in a test on 300 graded line-move
  signals, following "sharp money" moves did worse (39% wins), so it is not a confidence input (sharp.py VALIDATED = False).

### picks.json: optional top-level `no_bet_note` (text)
Present only when `picks` is empty: a clean "nothing worth betting" message. Cards never force picks; fewer than 4
(or none) is normal.

### results.json: optional trailing `scorecard` object (after the existing keys)
```
"scorecard": {
  "note": "what clv_pct / units_sized mean",
  "categories": {
    "<key>": {"label": "...", "status": "picks" | "tracking only", "status_note": "...",
              "combined": REC, "by_sport": {"NBA": REC, "NHL": REC, ...}}
  }
}
REC = {"plays": int, "wins": int, "losses": int, "pushes": int, "units": "+1.23", "roi": "+4.5%",
       "clv_pct": "45%" or "", "clv_plays": int, "units_sized": "+0.80" or "", "staked_sized": "12.50" or ""}
```
- category keys: `daily_picks`, `bet_alerts` (status "picks"); `totals_leans`, `props_unders`, `flagged_plays`
  (locksai_flag), `opening_value_signals` (opening_value), `move_signals` (status "tracking only" =
  "Tracking only, not picks"). `totals_leans` and `props_unders` are always present (may have 0 plays).
- `clv_pct`: share of graded plays with a recorded close whose number or price beat the closing line (clv > 0);
  `clv_plays` is how many plays had a close. "" when none.
- `units` is flat 1 unit per play. `units_sized` is the same plays at the edge-based size (sizing.py) where the play's
  EV was logged (flagged plays from bets.sqlite; daily picks from their `units` or "EV about x%" text); `staked_sized`
  is the units staked on those plays. "" when no play in the row had a logged edge.
- `lessons` (existing) stays the "What's working" list.

### results.json: optional timing_guide and market_study; trials gain mr_ rows (added 2026-12-15, betting_model/market_rules.py)
Output of the "why do books set lines this way" study (market_theory_backtest.py + market_theory_live.py, results in
history/market_rules.json). Optional trailing keys; read every field as optional and hide what is missing.
```
"timing_guide": [{"sport": "NBA"|"NCAAB"|"NFL"|"NHL"|"NCAAF"|"All", "market": "spread"|"total"|"moneyline"|"all"|"player props",
                  "when": "when to bet, plain text", "why": "the numbers behind it", "confidence": "low"|"low to medium"|"none"}]
"market_study": {"asof": "2026-12-15", "note": "...",
  "live_rules": [{"key": "ml_longshot", "label": "...", "effect": "cuts the bet size and warns"|"adds a note",
                  "status": "trial"|"rolled back", "sports": "all"|"nba, nfl", "text": "plain rule text", "evidence": "W-L, units, ROI, t"}],
  "tested": [{"rule", "sport", "bets", "record", "units", "roi", "verdict": "live trial"|"no edge, lesson only"|"clear loser, lesson only"|...}],  # max 60
  "line_accuracy": [{"sport", "games", "spread_error_open", "spread_error_close", "avg_move_points"}]}
```
- results.lessons now holds up to 16 lines (4 new market-study lessons are added).
- results.trials.items gains one row per market rule, key "mr_<rule>" (mr_ml_longshot, mr_prime_fav, mr_prime_dog, mr_against_big_move,
  mr_hook7_dog, mr_pop_dog, mr_bigger_bettors_with, mr_bigger_bettors_against), same fields as the other trial rows.
  A "caution" rule halves the bet size (floor 0.5u) and adds a warning to the pick's risk text; a "support" rule only adds a note.
  Each is scored on graded plays (control = no change) and rolled back automatically (history/trials_state.json).
- Daily picks (picks.json) get the warning inside their existing "risk" text and the trimmed "units"; no new pick keys.

### pregame.json (new feed, written by pregame_recheck.py from .github/workflows/locksai-pregame.yml every 15 min)
```
{"updated_at": "...Z", "checks": [{"date": "2026-12-15", "sport": "NBA"|"NHL", "game": "Away at Home", "pick": "...",
  "tip_time": "...", "status": "ok"|"pulled"|"downgraded", "reason": "plain text", "checked_at": "6:50 PM PT"}]}
```
Join to picks.json on (game, pick). About 45 minutes before tip it re-pulls NHL starting goalies (Daily Faceoff) and NBA
late scratches (official NBA injury report + ESPN) and compares them with injuries.json as of the pick. "pulled" = the
picked team lost its starting goalie or a key player (about 1+ point of impact): do not bet it. "downgraded" = an
opponent change, a total affected, a late scratch of unknown impact, or a goalie still unconfirmed: recheck the line.
A source outage never pulls a pick. picks.json itself is never changed. Only today's checks are kept.

### odds_check.json: two optional keys per game
- `reference_lines`: list of {book, via, spread, spread_odds, total, over_odds, under_odds, moneyline_home,
  moneyline_away, spread_other_odds} from Pinnacle (the sharp market reference) and Bovada, both public no-login odds.
  Offshore books: REFERENCE ONLY, never used as a pick's best price and not legal in most US states. `spread` is the
  home team's line; `spread_odds` is the home price and `spread_other_odds` the away price.
- `pinnacle_no_vig_home` (text, e.g. "48%" or ""): Pinnacle's moneyline win chance for the home team with the
  bookmaker margin removed.
- Line shopping (`lines`, best price) now also includes Fanatics, Bally Bet and Hard Rock via Action Network.

### Nightly parlay (parlay.py, chat only, logged to the picks log as <date>_locksai_parlay.json)
2 to 4 legs, spreads and totals that pass every gate, never two legs from one game, one book when 2+ legs share their
best-price book. Adds `ev` and `rules` to the logged file; `model_hit_prob` is the product of each leg's
market-weighted win chance.

### results.json: optional `trials` and `model_compare` (added 2026-12-15, betting_model/trials.py)
Trial changes are live but unproven; each is scored against the old behavior (the control) and rolled back
automatically when it does worse. The nightly settle (results.py) refreshes both.
```
"trials": {"model_version": "locksAI 2026-12-15 (...)", "note": "...",
  "items": [{"key": "edge_sizing"|"learned_gates"|"parlay_rules"|"sharp_signal", "label": "...",
             "status": "trial"|"rolled back"|"info only", "started": "2026-12-15", "control": "old behavior",
             "rule": "rollback rule", "evidence": "what the test showed", "control_rec": REC, "trial_rec": REC}]}
"model_compare": {"model_version": "...", "since": "2026-12-15", "note": "...",
  "control": BLOCK, "trial": BLOCK,                  # graded plays since 'since' (the fair, live test)
  "features": {"edge_sizing": {"label", "control": REC, "trial": REC}, "learned_gates": {...}},
  "history": {"control": BLOCK, "trial": BLOCK}}     # replay on earlier plays (in-sample for the gates: flattering)
BLOCK = {"label": "...", "combined": REC, "by_sport": {"NBA": REC, ...}}
```
REC is the scorecard record (plays, wins, losses, pushes, units, roi, clv_pct, clv_plays, units_sized, staked_sized).
control = every daily pick, bet alert and flagged play at flat 1 unit. trial = the same plays minus those the learned
per-sport gates reject (where the edge was logged), sized by edge, so its roi = units won / units staked.
`control_rec` / `trial_rec` are omitted for trials without a graded record yet (parlay_rules, sharp_signal).


## Added 2026-12-14: injury / weather notes and trial label (football_week.json and lookahead.json)

Optional trailing keys, appended in this order after the standard keys of each `football_week.json` game row and each
`lookahead.json` games row. All are plain text strings (max 600 characters). Rows without them keep the old layout.
The site must hide any field that is missing or empty and never invent values.

- `injury_adj` (text, e.g. "+0.8", "-1.2", "+0.0"): injury adjustment applied to the home margin, home view, in points
  (NFL: QB plus non-QB positional injuries; NBA/NCAAB: injuries; NHL: goalies and skaters). "" when none.
- `injury_notes` (plain text): which players drive it, most important first; parts on trial start with a label such as
  "QB adj ... (home view, trial)" or "injury adj ... (trial)". "" when none.
- `weather_note` (plain text): kickoff forecast (temperature, wind, precipitation) or "indoors ...", plus any weather
  adjustment to the total, and for NCAAF outdoor games the wind spread adjustment marked "(... wind, trial)".
- `model_trial` (plain text): trial label for the sport, e.g. "trial adjustments live: QB injury, non-QB injuries;
  shadow control tracked". "" when the sport has no trial adjustment live. Show it as a small label when not empty.

Trial adjustments (started 2026-12-14) are live projections, not proven edges. A shadow control (the model without the
trial adjustments) is logged in history/trial_shadow.csv and compared weekly by trial_guard.py in the weekly retune job;
a trial that does worse than the control (win log loss worse by more than 0.002 over at least 40 graded games) is
rolled back automatically.
