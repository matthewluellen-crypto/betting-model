"""NFL features, built the same way as college v2/v3 and walk-forward only.

Every rating and average on a row uses only games completed before that row's week (or, for Elo, before that
game's kickoff). 2021 is warm-up: it feeds ratings and last-season averages but is never trained or tested on.

  mov_elo_diff       margin-aware Elo (K scaled by log(1 + margin), capped 2.0, floored 0.5). Home advantage and K
                     are fitted on the 2022-2023 training games only (grid search on log loss), not copied from
                     college.
  ls_diff, off_diff, def_diff   least-squares margin and offense/defense ratings, solved before each week on every
                     completed game before it (the college function, src.features.add_ls_ratings)
  EPA features       nflverse play-by-play: per team-game offensive EPA per play, success rate, explosiveness (mean
                     EPA of successful plays) and the same allowed on defense; pre-game averages over this season's
                     earlier games blended with last season's average at a weight of 3 games (as college v3)
  rest_diff          home rest days minus away rest days (nflverse; a bye shows as 14)
  weather, indoor    Open-Meteo at kickoff hour; dome or closed retractable roof = indoor, wind 0
  qb_out             from the hand-filled nfl_qb_out.csv: it has no rows, so qb_out is all zeros
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import nfl_data
from src.features import PRIOR_GAMES, add_ls_ratings

ROOT = Path(__file__).resolve().parent.parent
TRAIN_SEASONS = [2022, 2023]
ELO_START = 1500.0
ELO_HFA_GRID = np.arange(0, 101, 5)       # Elo points
ELO_K_GRID = np.arange(5, 41, 2.5)
STATS = ["off_epa", "def_epa", "off_sr", "def_sr", "off_expl", "def_expl"]
EPA_NEW = ["epa_diff", "off_epa_diff", "def_epa_diff", "success_rate_diff", "explosiveness_diff",
           "matchup_home", "matchup_away"]
CANDIDATES = ["mov_elo_diff", "ls_diff", "off_diff", "def_diff", *EPA_NEW, "rest_diff", "neutral_site", "indoor",
              "wind_mph", "temp_f", "precip_in"]


def run_elo(h, hfa, k):
    """Margin-aware Elo in kickoff order. Returns pre-game home/away ratings and the pre-game home win probability."""
    r, ph, pa, pw = {}, np.empty(len(h)), np.empty(len(h)), np.empty(len(h))
    for i, g in enumerate(h.itertuples()):
        rh, ra = r.get(g.home, ELO_START), r.get(g.away, ELO_START)
        diff = rh - ra + (0 if g.neutral_site else hfa)
        e = 1 / (1 + 10 ** (-diff / 400))
        ph[i], pa[i], pw[i] = rh, ra, e
        if g.completed:
            res = 1.0 if g.margin > 0 else 0.0 if g.margin < 0 else 0.5
            mult = min(2.0, max(0.5, float(np.log1p(abs(g.margin)))))
            r[g.home], r[g.away] = rh + k * mult * (res - e), ra - k * mult * (res - e)
    return ph, pa, pw, r


def fit_elo(h):
    """Grid search home advantage and K on log loss of the Elo win probability over the training games."""
    m = (h.season.isin(TRAIN_SEASONS) & h.completed & (h.margin != 0)).to_numpy()
    y = (h.margin[m] > 0).to_numpy(float)
    best, surface = None, {}
    for hfa in ELO_HFA_GRID:
        for k in ELO_K_GRID:
            p = np.clip(run_elo(h, hfa, k)[2][m], 1e-6, 1 - 1e-6)
            ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
            surface[float(hfa)] = min(ll, surface.get(float(hfa), ll))
            if best is None or ll < best[0]:
                best = (ll, float(hfa), float(k))
    return {"elo_hfa": best[1], "elo_k": best[2], "elo_logloss_train": best[0], "elo_hfa_surface": surface}


def ls_home_advantage(h):
    """Home advantage in points from one least-squares fit on the completed, non-neutral-aware training games."""
    d = h[h.season.isin(TRAIN_SEASONS) & h.completed]
    teams = sorted(set(d.home) | set(d.away))
    ix = {t: i for i, t in enumerate(teams)}
    A = np.zeros((len(d), len(teams) + 1))
    A[np.arange(len(d)), d.home.map(ix)] = 1
    A[np.arange(len(d)), d.away.map(ix)] = -1
    A[:, -1] = 1 - d.neutral_site.to_numpy(float)
    return float(np.linalg.lstsq(A, d.margin.to_numpy(float), rcond=None)[0][-1])


def team_games():
    """One row per team per game from play-by-play: offense and defense EPA per play, success rate, explosiveness."""
    rows = []
    for s in nfl_data.SEASONS:
        p = nfl_data.pbp(s)
        p = p[((p["pass"] == 1) | (p["rush"] == 1)) & p.epa.notna() & p.posteam.notna() & p.defteam.notna()]
        g = p.groupby(["game_id", "posteam", "defteam"])
        off = pd.DataFrame({"epa": g.epa.mean(), "sr": g.success.mean(),
                            "expl": g.apply(lambda x: x.epa[x.success == 1].mean(), include_groups=False),
                            "plays": g.size()}).reset_index()
        rows.append(off)
    o = pd.concat(rows, ignore_index=True)
    off = o.rename(columns={"posteam": "team", "defteam": "opp", "epa": "off_epa", "sr": "off_sr", "expl": "off_expl"})
    dfn = o.rename(columns={"defteam": "team", "posteam": "opp", "epa": "def_epa", "sr": "def_sr", "expl": "def_expl"})
    return off[["game_id", "team", "off_epa", "off_sr", "off_expl", "plays"]].merge(
        dfn[["game_id", "team", "def_epa", "def_sr", "def_expl"]], on=["game_id", "team"])


def add_epa(h):
    tg = team_games().merge(h[["game_id", "season", "kickoff_utc"]], on="game_id")
    by_team = {t: d.sort_values("kickoff_utc") for t, d in tg.groupby("team")}
    season_mean = tg.groupby(["team", "season"])[STATS].mean()
    vals = {f"{side}_{c}": np.full(len(h), np.nan) for side in ("home", "away") for c in STATS}
    for _, wk in h.groupby(["season", "week"], sort=False):
        start, season, cache = wk.kickoff_utc.min(), wk.season.iloc[0], {}
        for side in ("home", "away"):
            for i, t in zip(h.index.get_indexer(wk.index), wk[side]):
                if t not in cache:
                    d = by_team.get(t)
                    cur = d[(d.season == season) & (d.kickoff_utc < start)][STATS] if d is not None else None
                    prior = season_mean.loc[(t, season - 1)] if (t, season - 1) in season_mean.index else None
                    out = {}
                    for c in STATS:
                        n = int(cur[c].notna().sum()) if cur is not None else 0
                        tot = float(cur[c].sum()) if n else 0.0
                        if prior is not None and pd.notna(prior[c]):
                            out[c] = (tot + PRIOR_GAMES * float(prior[c])) / (n + PRIOR_GAMES)
                        else:
                            out[c] = tot / n if n else np.nan
                    cache[t] = out
                for c in STATS:
                    vals[f"{side}_{c}"][i] = cache[t][c]
    for c, v in vals.items():
        h[c] = v
    h["epa_diff"] = (h.home_off_epa - h.home_def_epa) - (h.away_off_epa - h.away_def_epa)
    h["off_epa_diff"] = h.home_off_epa - h.away_off_epa
    h["def_epa_diff"] = -h.home_def_epa + h.away_def_epa            # defense quality: allowing less EPA is better
    h["success_rate_diff"] = (h.home_off_sr - h.home_def_sr) - (h.away_off_sr - h.away_def_sr)
    h["explosiveness_diff"] = (h.home_off_expl - h.home_def_expl) - (h.away_off_expl - h.away_def_expl)
    h["matchup_home"] = h.home_off_epa + h.away_def_epa             # home offense against what away defense allows
    h["matchup_away"] = h.away_off_epa + h.home_def_epa
    return h


def add_qb(h):
    path = ROOT / "nfl_qb_out.csv"
    if not path.exists():
        path.write_text("game_id,team,qb_out,source\n")
    h["qb_out"] = 0
    q = pd.read_csv(path).dropna(subset=["game_id", "qb_out"])
    for r in q.itertuples():
        m = h.game_id == r.game_id
        sign = np.where(h.loc[m, "home"] == r.team, 1, np.where(h.loc[m, "away"] == r.team, -1, 0))
        h.loc[m, "qb_out"] += sign * int(r.qb_out)
    return h


def build(weather_pickle=None):
    """The full NFL game table with every candidate feature. Returns (frame, elo_info)."""
    h = nfl_data.game_table()
    if weather_pickle:
        w = pd.read_pickle(weather_pickle)
    else:
        w = nfl_data.add_weather(h)
    h = h.merge(w[["game_id", "wind_mph", "temp_f", "precip_in", "weather_source", "weather_note"]], on="game_id",
                how="left")
    h = h.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    elo = fit_elo(h)
    ph, pa, _, final = run_elo(h, elo["elo_hfa"], elo["elo_k"])
    h["home_mov_elo"], h["away_mov_elo"] = ph, pa
    h["mov_elo_diff"] = h.home_mov_elo - h.away_mov_elo + (1 - h.neutral_site) * elo["elo_hfa"]
    elo["ls_hfa_points"] = ls_home_advantage(h)
    elo["final_elo"] = final
    # least-squares ratings: the college function, on the NFL frame
    h["home_id"], h["away_id"], h["home_pts"], h["away_pts"] = h.home, h.away, h.home_pts, h.away_pts
    h = add_ls_ratings(h)
    h = add_epa(h)
    h = add_qb(h)
    return h, elo
