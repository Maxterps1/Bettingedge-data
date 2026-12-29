"""Per-sport settings. Defaults are starting points: backtest.py tunes the rating hyper-parameters and
probability scales on the 2025-26 season and writes them to calibration.json, which overrides these."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"      # raw API responses (safe to delete; will be re-downloaded)
INPUTS = ROOT / "inputs"         # your manual injury / goalie / line inputs
REPORTS = ROOT / "reports"
LOCAL_TZ = "America/Los_Angeles"


@dataclass
class SportConfig:
    key: str
    espn_path: str
    scoreboard_extra: str
    seasons: dict                     # label -> (first date, last date); order matters (prior season = previous)
    half_life_days: float             # recency weighting of games inside a season
    ridge: float                      # shrinkage of team ratings toward their prior
    margin_sigma: float               # Normal scale mapping projected margin -> win / cover probability
    total_sigma: float                # Normal scale for totals
    hca_prior: float                  # typical home edge (points or goals)
    blend_model_weight: float = 0.1   # fallback share of the model vs market if not fitted
    min_edge_ev: float = 0.025        # flag only if EV at the best price >= 2.5% ...
    min_edge_points: float = 1.0      # ... and the model disagrees with the market by at least this much
    extra: dict = field(default_factory=dict)


SEASONS_BASKETBALL_NBA = {"2024-25": ("2024-10-22", "2025-06-22"), "2025-26": ("2025-10-21", "2026-06-20"),
                          "2026-27": ("2026-10-20", "2027-06-20")}
SEASONS_NHL = {"2024-25": ("2024-10-04", "2025-06-20"), "2025-26": ("2025-10-07", "2026-06-20"),
               "2026-27": ("2026-10-06", "2027-06-20")}
SEASONS_NCAAB = {"2024-25": ("2024-11-04", "2025-04-08"), "2025-26": ("2025-11-03", "2026-04-07"),
                 "2026-27": ("2026-11-02", "2027-04-07")}

# Football seasons are labelled like the others ("2025-26" = the 2025 season, ending with its bowls / playoffs)
SEASONS_NFL = {"2024-25": ("2024-09-05", "2025-02-14"), "2025-26": ("2025-09-04", "2026-02-11"),
               "2026-27": ("2026-09-01", "2027-02-15")}
SEASONS_NCAAF = {"2024-25": ("2024-08-24", "2025-01-21"), "2025-26": ("2025-08-23", "2026-01-20"),
                 "2026-27": ("2026-08-22", "2027-01-27")}
FOOTBALL = ("nfl", "ncaaf")

COMMON = {"min_model_weight": 0.1,       # floor on the model's share even if the backtest says ~0
          "min_prob_gap": 0.03,          # raw model prob must beat market fair prob by 3 points
          "ml_price_range": (-500, 300),  # skip favorites heavier than -500 (-500 allowed) and longshots over +300
          "max_ev": 0.15}                # claimed EV above this = suspect data, never flagged

SPORTS = {
    "nba": SportConfig(
        key="nba", espn_path="basketball/nba", scoreboard_extra="", seasons=SEASONS_BASKETBALL_NBA,
        half_life_days=45, ridge=6.0, margin_sigma=12.5, total_sigma=18.5, hca_prior=2.5,
        extra={**COMMON, "carryover": 0.7, "hca_strength": 300.0},
    ),
    "nhl": SportConfig(
        key="nhl", espn_path="hockey/nhl", scoreboard_extra="", seasons=SEASONS_NHL,
        half_life_days=60, ridge=25.0, margin_sigma=2.3, total_sigma=2.3, hca_prior=0.15, min_edge_points=0.15,
        extra={**COMMON, "carryover": 0.6, "hca_strength": 300.0, "goal_weight": 0.4,
               "backup_goalie_ga": 0.20, "ot_home_win": 0.52},
    ),
    "ncaab": SportConfig(
        key="ncaab", espn_path="basketball/mens-college-basketball", scoreboard_extra="&groups=50&limit=500",
        seasons=SEASONS_NCAAB, half_life_days=40, ridge=4.0, margin_sigma=11.0, total_sigma=16.5, hca_prior=3.0,
        min_edge_points=1.5,
        extra={**COMMON, "carryover": 0.6, "hca_strength": 1000.0, "trank_weight": 0.5},
    ),
    # Football: points ridge ratings (same engine), weekly games, so carry-over and recency matter more.
    # ESPN group 80 = FBS (includes FBS vs FCS games; FCS teams get ratings from those games only).
    "nfl": SportConfig(
        key="nfl", espn_path="football/nfl", scoreboard_extra="", seasons=SEASONS_NFL,
        half_life_days=60, ridge=3.0, margin_sigma=13.5, total_sigma=13.5, hca_prior=1.5, min_edge_points=1.5,
        extra={**COMMON, "carryover": 0.5, "hca_strength": 300.0, "min_team_games": 8},
    ),
    "ncaaf": SportConfig(
        key="ncaaf", espn_path="football/college-football", scoreboard_extra="&groups=80&limit=300",
        seasons=SEASONS_NCAAF, half_life_days=60, ridge=1.0, margin_sigma=16.0, total_sigma=16.0, hca_prior=2.5,
        min_edge_points=2.0,
        extra={**COMMON, "carryover": 0.6, "hca_strength": 300.0},
    ),
}

# ------------------------------------------------------------------ line-move monitor thresholds (monitor.py)
# "15% or more change" from the user's request, interpreted per market. Change these numbers to retune alerts.
MOVE_THRESHOLDS = {
    "nba":   {"spread": 2.0, "total": 3.0, "ml_rel": 0.15},
    "ncaab": {"spread": 2.0, "total": 3.0, "ml_rel": 0.15},
    "nhl":   {"spread": 1.0, "total": 0.5, "ml_rel": 0.15},   # NHL spread = puck line (rarely moves off 1.5)
    "nfl":   {"spread": 2.0, "total": 3.0, "ml_rel": 0.15},   # user rule 2026-12-08; smaller spread moves that cross 3 or 7 also alert
    "ncaaf": {"spread": 2.0, "total": 3.0, "ml_rel": 0.15},
}
# Week-ahead tracking (Dec 9 2026): how many Pacific dates, counting today, monitor.py snapshots and export_slate_games.py
# projects for lookahead.json. Limits are set by what books post: NFL lines are up for the whole current NFL week, NCAAF
# bowl lines go up weeks ahead, NBA/NCAAB lines usually appear 1 day out (a few NCAAB Saturday lines 3 days out) and NHL
# lines only on the day. Games with no posted lines are not stored; the first snapshot we see is the "first seen" opener
# when Action Network has no opener of its own. UFC: upcoming cards within UFC_LOOKAHEAD_DAYS days.
LOOKAHEAD_DAYS = {"nfl": 7, "ncaaf": 21, "nba": 5, "nhl": 4, "ncaab": 5}
UFC_LOOKAHEAD_DAYS = 28
# NFL spread key numbers: a spread move that crosses one of these (by absolute value), even if smaller than the
# spread threshold above, is still an alert, tagged "crossed key number 3" / "crossed key number 7".
NFL_SPREAD_KEY_NUMBERS = (3.0, 7.0)
STEAM_MIN_BOOKS = 3            # books moving the same way between two consecutive snapshots = steam
STEAM_MIN_STEP = {"nba": 1.0, "ncaab": 1.0, "nhl": 0.5, "nfl": 0.5, "ncaaf": 1.0}       # per-book spread/total step that counts as a move
SHARP_GAP = 10                 # money % minus tickets % on one side (percentage points) = sharp-money signal
RLM_TICKETS = 60               # line moves AGAINST a side holding >= this % of tickets = reverse line movement
# Opening-line value: locksAI margin vs opening spread (points); NHL uses win-probability gap vs opening moneyline.
OPEN_VALUE = {"nba": {"points": 3.0}, "ncaab": {"points": 3.0}, "nhl": {"prob": 0.04}, "nfl": {"points": 2.5},
              "ncaaf": {"points": 4.0}}
OPEN_VALUE_MIN_PRICE = -125    # do not suggest a side priced worse than this
PLAYBOOK_MIN_SAMPLES = 30      # below this a playbook row says "insufficient data"
