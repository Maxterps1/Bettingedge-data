"""Power ratings: recency-weighted ridge regression of points (or goals / expected goals) scored on
team offence, opponent defence, home edge and back-to-back fatigue, with each team's rating shrunk
toward a regressed version of its previous-season rating.

This mirrors the core of how books build an opening number: a rating per team (carried over from last
season and updated as games come in), adjusted for venue and rest, turned into a projected score per side.

  score(team vs opp) = mu + 0.5*home_edge*(+1 home / -1 away / 0 neutral)
                       + b2b_self*[team on 2nd night] + b2b_opp*[opp on 2nd night] + off[team] + def[opp]
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import SportConfig

N_FIXED = 4  # mu, home_edge, b2b_self, b2b_opp


def add_rest(df: pd.DataFrame) -> pd.DataFrame:
    """Days since each team's previous game (any game on the schedule) and back-to-back flags."""
    df = df.sort_values("start_utc").copy()
    d = pd.to_datetime(df["date"])
    long = pd.concat([
        pd.DataFrame({"idx": df.index, "team": df["home_id"], "d": d, "side": "home"}),
        pd.DataFrame({"idx": df.index, "team": df["away_id"], "d": d, "side": "away"}),
    ]).sort_values(["team", "d"])
    long["rest"] = long.groupby("team")["d"].diff().dt.days
    for side in ("home", "away"):
        s = long[long.side == side].set_index("idx")["rest"]
        df[f"rest_{side}"] = s.reindex(df.index)
        df[f"b2b_{side}"] = (df[f"rest_{side}"] == 1).astype(float)
    return df


def _targets(h: pd.DataFrame, cfg: SportConfig, home_col: str, away_col: str, margin_cap: float | None = None):
    hs, as_ = h[home_col].to_numpy(float), h[away_col].to_numpy(float)
    if margin_cap:
        # blowout cap (football): keep each game's total, cap its margin at +-margin_cap points
        tot, m = hs + as_, np.clip(hs - as_, -margin_cap, margin_cap)
        hs, as_ = (tot + m) / 2, (tot - m) / 2
    if cfg.key == "nhl" and home_col == "home_score" and "shootout" in h:
        # the shootout winner is credited one goal; for ratings treat a shootout as a tie
        so = h["shootout"].fillna(False).to_numpy(bool)
        hs, as_ = hs - (so & (hs > as_)), as_ - (so & (as_ > hs))
    return hs, as_


class RidgeRatings:
    def __init__(self, cfg: SportConfig, season_start: str, prior: dict | None = None,
                 home_col: str = "home_score", away_col: str = "away_score", half_life: float | None = None,
                 ridge: float | None = None, margin_cap: float | None = None):
        self.cfg = cfg
        self.margin_cap = margin_cap
        self.season_start = dt.date.fromisoformat(season_start)
        self.prior = prior or {}
        self.home_col, self.away_col = home_col, away_col
        self.half_life = half_life or cfg.half_life_days
        self.ridge = ridge or cfg.ridge
        self.teams: dict[str, int] = {}
        self.beta = np.zeros(N_FIXED)
        self.games_played: dict[str, int] = {}

    def fit(self, hist: pd.DataFrame, asof: dt.date, until_end: bool = False):
        dates = pd.to_datetime(hist["date"]).dt.date
        mask = hist["completed"] & (dates >= self.season_start) & (dates < asof)
        h = hist[mask].dropna(subset=[self.home_col, self.away_col])
        prior_off, prior_def = self.prior.get("off", {}), self.prior.get("def", {})
        teams = sorted(set(h.home_id) | set(h.away_id) | set(prior_off))
        self.teams = {t: i for i, t in enumerate(teams)}
        self.games_played = pd.concat([h.home_id, h.away_id]).value_counts().to_dict()
        n, k = len(h), len(teams)
        p = N_FIXED + 2 * k
        # prior means: last season's regressed ratings (0 for teams without one)
        b0 = np.zeros(p)
        b0[0] = self.prior.get("mu", h[[self.home_col, self.away_col]].stack().mean() if n else 0.0)
        b0[1] = self.prior.get("home_edge", self.cfg.hca_prior)
        for t, i in self.teams.items():
            b0[N_FIXED + i] = prior_off.get(t, 0.0)
            b0[N_FIXED + k + i] = prior_def.get(t, 0.0)
        lam = np.full(p, self.ridge)
        lam[0] = 1e-3 if n else 1e6
        lam[1] = self.cfg.extra.get("hca_strength", 300.0)  # strong prior: early schedules confound home edge
        lam[2:4] = 50.0
        if n == 0:
            self.beta = b0
            return self
        hs, as_ = _targets(h, self.cfg, self.home_col, self.away_col, self.margin_cap)
        age = np.array([(asof - d).days for d in pd.to_datetime(h["date"]).dt.date], float)
        w = 0.5 ** (age / self.half_life)
        hi = h["home_id"].map(self.teams).to_numpy()
        ai = h["away_id"].map(self.teams).to_numpy()
        home = 1 - h["neutral"].to_numpy(float)
        b2bh, b2ba = h["b2b_home"].fillna(0).to_numpy(float), h["b2b_away"].fillna(0).to_numpy(float)
        ones = np.ones(n)
        # sparse rows: (column index, value) x 6 for each of the 2n observations
        idx = np.vstack([
            np.column_stack([0 * ones, 1 * ones, 2 * ones, 3 * ones, N_FIXED + hi, N_FIXED + k + ai]),
            np.column_stack([0 * ones, 1 * ones, 2 * ones, 3 * ones, N_FIXED + ai, N_FIXED + k + hi]),
        ]).astype(int)
        val = np.vstack([
            np.column_stack([ones, 0.5 * home, b2bh, b2ba, ones, ones]),
            np.column_stack([ones, -0.5 * home, b2ba, b2bh, ones, ones]),
        ])
        y = np.concatenate([hs, as_])
        W = np.concatenate([w, w])
        A = np.zeros((p, p))
        rr = np.repeat(idx, 6, axis=1).ravel()
        cc = np.tile(idx, (1, 6)).ravel()
        vv = (np.repeat(val, 6, axis=1) * np.tile(val, (1, 6)) * W[:, None]).ravel()
        np.add.at(A, (rr, cc), vv)
        b = np.zeros(p)
        np.add.at(b, idx.ravel(), (val * (W * y)[:, None]).ravel())
        A[np.diag_indices(p)] += lam
        b += lam * b0
        self.beta = np.linalg.solve(A, b)
        return self

    def team_rating(self, tid: str) -> tuple[float, float]:
        i = self.teams.get(tid)
        if i is None:
            return 0.0, 0.0
        k = len(self.teams)
        return float(self.beta[N_FIXED + i]), float(self.beta[N_FIXED + k + i])

    def predict(self, games: pd.DataFrame) -> pd.DataFrame:
        b = self.beta
        rows = []
        for g in games.itertuples(index=False):
            oh, dh = self.team_rating(g.home_id)
            oa, da = self.team_rating(g.away_id)
            home = 0.0 if g.neutral else 1.0
            b2bh = 0.0 if pd.isna(getattr(g, "b2b_home", 0)) else getattr(g, "b2b_home", 0)
            b2ba = 0.0 if pd.isna(getattr(g, "b2b_away", 0)) else getattr(g, "b2b_away", 0)
            ph = b[0] + 0.5 * b[1] * home + b[2] * b2bh + b[3] * b2ba + oh + da
            pa = b[0] - 0.5 * b[1] * home + b[2] * b2ba + b[3] * b2bh + oa + dh
            rows.append({"game_id": g.game_id, "proj_home": ph, "proj_away": pa, "proj_margin": ph - pa,
                         "proj_total": ph + pa, "gp_home": self.games_played.get(g.home_id, 0),
                         "gp_away": self.games_played.get(g.away_id, 0)})
        return pd.DataFrame(rows)

    def to_prior(self, carryover: float) -> dict:
        """Regress this season's ratings toward average for use as next season's starting point."""
        k = len(self.teams)
        return {"mu": float(self.beta[0]), "home_edge": float(self.beta[1]),
                "off": {t: carryover * float(self.beta[N_FIXED + i]) for t, i in self.teams.items()},
                "def": {t: carryover * float(self.beta[N_FIXED + k + i]) for t, i in self.teams.items()}}

    def summary(self) -> dict:
        return {"mu": round(float(self.beta[0]), 3), "home_edge": round(float(self.beta[1]), 3),
                "b2b_self": round(float(self.beta[2]), 3), "b2b_opp": round(float(self.beta[3]), 3)}


_PRIOR_CACHE: dict = {}


def season_prior(cfg: SportConfig, games: pd.DataFrame, season: str, carryover: float,
                 home_col: str = "home_score", away_col: str = "away_score", ridge: float | None = None,
                 margin_cap: float | None = None) -> dict:
    """End-of-season ratings for `season` (all its games, mild recency weighting), regressed by `carryover`."""
    key = (cfg.key, season, home_col, carryover, ridge, len(games), margin_cap)
    if key in _PRIOR_CACHE:
        return _PRIOR_CACHE[key]
    s, e = cfg.seasons[season]
    sub = games[games["season"] == season]
    if sub.empty or sub[home_col].isna().all():
        _PRIOR_CACHE[key] = {}
        return {}
    end = pd.to_datetime(sub["date"]).dt.date.max() + dt.timedelta(days=1)
    m = RidgeRatings(cfg, s, None, home_col, away_col, half_life=120, ridge=ridge, margin_cap=margin_cap).fit(sub, end)
    pr = m.to_prior(carryover)
    _PRIOR_CACHE[key] = pr
    return pr
