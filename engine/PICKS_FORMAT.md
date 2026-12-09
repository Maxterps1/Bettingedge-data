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
