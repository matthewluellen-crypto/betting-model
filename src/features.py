"""Build one feature row per game (v1: five features, no more).

elo_diff     home Elo minus away Elo, plus 50 when the game is not neutral site.
             Ratings start at 1500, K=20, update in kickoff order, and every
             row uses only ratings from before that game. Ratings carry over
             between seasons unchanged.
wind_mph     kickoff-hour 10 m wind speed at the stadium; 0 for domes.
rest_diff    home days of rest minus away days of rest, within the season.
             0 when either team has no earlier game this season or is not an
             FBS team (FCS schedules are not downloaded, so their rest is unknown).
qb_out       home QB out (1) minus away QB out (1), from qb_out.csv, which is
             filled by hand from named news sources. Default 0.
neutral_site 1 if ESPN marks the game neutral site.

v2 adds margin-aware ratings (the v1 columns and functions above are unchanged). They are computed on a longer
history that starts in 2021 (2021-2022 are rating warm-up only), then merged onto the v1 rows by game_id:
mov_elo_diff Elo with a margin-of-victory multiplier: same start 1500, K=20, +50 home, none at neutral sites,
             kickoff order, demo games held out; K is multiplied by log(1 + |margin|), clipped to 0.5..2.0.
ls_diff      least-squares rating difference (home minus away). Each completed game is one equation
             home_rating - away_rating + home_advantage = margin (no home advantage at neutral sites), solved
             with numpy lstsq (minimum norm). Recomputed before each week from every completed game whose
             kickoff is before that week's first kickoff.
off_diff     least-squares offense rating, home minus away. Each game gives two equations,
def_diff     pts_scored = mean + off(team) - def(opponent) + home_advantage, so off is points scored above
             average and def is points prevented below average (higher is better). Same weekly schedule.
temp_f, precip_in, indoor are candidate v2 features already in the table.

v3 adds efficiency and matchup features from CollegeFootballData game-level stats (src/cfbd.py). For each team and
each ESPN week, a team's value is the average of its games this season that kicked off before the week's first
kickoff, blended with its previous-season average counted as 3 games (so week 1 is not empty); a team with neither
has no value (filled with the training mean by the backtest). Then home minus away:
ppa_diff            net PPA per play (offense PPA minus PPA allowed)
off_ppa_diff        offense PPA per play
def_ppa_diff        defense quality: PPA allowed, sign flipped, so higher is better
success_rate_diff   net success rate (offense minus allowed)
explosiveness_diff  net explosiveness (offense minus allowed)
havoc_diff          net havoc rate (created by the defense minus allowed by the offense)
matchup_home        home offense PPA minus away defense quality (= home off PPA + away PPA allowed)
matchup_away        away offense PPA minus home defense quality
plays_diff          offensive plays per game (tempo)
wind_x_pass_diff    wind_mph times (home pass share minus away pass share)
away_travel_mi      miles from the away team's usual home stadium to this venue (haversine, data/stadiums.csv)
tz_diff             time zones crossed by the away team, approximated from longitude (round(lon / 15))
Special teams (field goals, punts) are not used: CFBD has them only as season totals, which would include games
played after the one being predicted.
"""
import numpy as np
from pathlib import Path

import pandas as pd

from src.load_cfb import SEASONS, WARMUP_SEASONS, load_cfb
from src.stadiums import build_stadiums
from src.weather import get_weather

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["elo_diff", "wind_mph", "rest_diff", "qb_out", "neutral_site"]
ELO_START, ELO_K, ELO_HFA = 1500.0, 20.0, 50.0
V2_NEW = ["mov_elo_diff", "ls_diff", "off_diff", "def_diff", "temp_f", "precip_in", "indoor"]
V3_STATS = ["off_ppa", "def_ppa", "off_sr", "def_sr", "off_expl", "def_expl", "off_havoc", "def_havoc", "plays",
            "pass_share"]
V3_NEW = ["ppa_diff", "off_ppa_diff", "def_ppa_diff", "success_rate_diff", "explosiveness_diff", "havoc_diff",
          "matchup_home", "matchup_away", "plays_diff", "wind_x_pass_diff", "away_travel_mi", "tz_diff"]
V3_TEAM_COLS = [f"{side}_{c}" for side in ("home", "away") for c in V3_STATS]
PRIOR_GAMES = 3          # weight of last season's average, in games
V2_RATING_COLS = ["home_mov_elo", "away_mov_elo", "mov_elo_diff", "home_ls", "away_ls", "ls_diff",
                  "home_off", "away_off", "off_diff", "home_def", "away_def", "def_diff"]

# Dec 18-19, 2026 CFP first round: held out of training and backtest (demo set).
DEMO_GAME_IDS = ["401874295", "401874296", "401874297", "401874298"]


def add_elo(g):
    ratings, pre_h, pre_a = {}, [], []
    for r in g.itertuples():
        rh = ratings.get(r.home_id, ELO_START)
        ra = ratings.get(r.away_id, ELO_START)
        pre_h.append(rh)
        pre_a.append(ra)
        if r.completed and r.game_id not in DEMO_GAME_IDS:
            diff = rh - ra + (0 if r.neutral_site else ELO_HFA)
            exp_home = 1 / (1 + 10 ** (-diff / 400))
            result = 1.0 if r.margin > 0 else 0.0 if r.margin < 0 else 0.5
            ratings[r.home_id] = rh + ELO_K * (result - exp_home)
            ratings[r.away_id] = ra - ELO_K * (result - exp_home)
    g["home_elo"], g["away_elo"] = pre_h, pre_a
    g["elo_diff"] = g.home_elo - g.away_elo + (1 - g.neutral_site) * ELO_HFA
    return g


def add_rest(g):
    long = pd.concat([
        g[["game_id", "season", "kickoff_utc", "home_id"]].rename(columns={"home_id": "team"}).assign(side="home"),
        g[["game_id", "season", "kickoff_utc", "away_id"]].rename(columns={"away_id": "team"}).assign(side="away"),
    ]).sort_values("kickoff_utc")
    counts = long.groupby(["season", "team"]).size()
    fbs = set(counts[counts >= 6].index)  # FBS teams play 12+ games here; FCS teams 1-2
    long["fbs"] = [(s, t) in fbs for s, t in zip(long.season, long.team)]
    long["rest"] = long.groupby(["season", "team"]).kickoff_utc.diff().dt.total_seconds() / 86400
    long.loc[~long.fbs, "rest"] = None
    w = long.pivot(index="game_id", columns="side", values="rest")
    g = g.merge(w.rename(columns={"home": "home_rest", "away": "away_rest"}), on="game_id", how="left")
    g["rest_diff"] = (g.home_rest - g.away_rest).round().fillna(0.0)
    return g


def add_qb(g):
    path = ROOT / "qb_out.csv"
    g["qb_out"] = 0
    if path.exists():
        q = pd.read_csv(path, dtype={"game_id": str}).dropna(subset=["game_id", "qb_out"])
        for r in q.itertuples():
            m = g.game_id == r.game_id
            if not m.any():
                continue
            sign = 1 if g.loc[m, "home"].iloc[0] == r.team else -1 if g.loc[m, "away"].iloc[0] == r.team else 0
            g.loc[m, "qb_out"] += sign * int(r.qb_out)
    return g


def add_mov_elo(h):
    """Margin-of-victory Elo, game by game in kickoff order; each row gets ratings from before its kickoff."""
    ratings, pre_h, pre_a = {}, [], []
    for r in h.itertuples():
        rh = ratings.get(r.home_id, ELO_START)
        ra = ratings.get(r.away_id, ELO_START)
        pre_h.append(rh)
        pre_a.append(ra)
        if r.completed and r.game_id not in DEMO_GAME_IDS:
            diff = rh - ra + (0 if r.neutral_site else ELO_HFA)
            exp_home = 1 / (1 + 10 ** (-diff / 400))
            result = 1.0 if r.margin > 0 else 0.0 if r.margin < 0 else 0.5
            mult = min(2.0, max(0.5, float(np.log1p(abs(r.margin)))))
            ratings[r.home_id] = rh + ELO_K * mult * (result - exp_home)
            ratings[r.away_id] = ra - ELO_K * mult * (result - exp_home)
    h["home_mov_elo"], h["away_mov_elo"] = pre_h, pre_a
    h["mov_elo_diff"] = h.home_mov_elo - h.away_mov_elo + (1 - h.neutral_site) * ELO_HFA
    return h


def _ls_solve(past, teams):
    """Least-squares margin ratings and offense/defense ratings from the completed games in `past`."""
    idx = {t: i for i, t in enumerate(teams)}
    n, T = len(past), len(teams)
    hi = past.home_id.map(idx).to_numpy()
    ai = past.away_id.map(idx).to_numpy()
    hfa = (1 - past.neutral_site.to_numpy(float))
    rows = np.arange(n)
    # margin: rating(home) - rating(away) + hfa * home_advantage = margin
    A = np.zeros((n, T + 1))
    A[rows, hi] = 1.0
    A[rows, ai] = -1.0
    A[:, T] = hfa
    rating = np.linalg.lstsq(A, past.margin.to_numpy(float), rcond=None)[0][:T]
    # points: mean + off(scorer) - def(opponent) + hfa * home_advantage = points scored
    B = np.zeros((2 * n, 2 * T + 2))
    B[rows, hi] = 1.0                    # home offense
    B[rows, T + ai] = -1.0               # away defense
    B[rows, 2 * T] = 1.0                 # mean
    B[rows, 2 * T + 1] = hfa
    B[n + rows, ai] = 1.0                # away offense
    B[n + rows, T + hi] = -1.0           # home defense
    B[n + rows, 2 * T] = 1.0
    y = np.concatenate([past.home_pts.to_numpy(float), past.away_pts.to_numpy(float)])
    sol = np.linalg.lstsq(B, y, rcond=None)[0]
    return rating, sol[:T], sol[T:2 * T]


def add_ls_ratings(h):
    """Weekly least-squares ratings: before each ESPN week, solve on every completed, non-demo game whose kickoff
    is before that week's first kickoff. Teams with no earlier game get 0 (the minimum-norm solution)."""
    teams = sorted(set(h.home_id) | set(h.away_id))
    idx = {t: i for i, t in enumerate(teams)}
    done = h[h.completed & ~h.game_id.isin(DEMO_GAME_IDS)]
    out = {c: np.zeros(len(h)) for c in ("home_ls", "away_ls", "home_off", "away_off", "home_def", "away_def")}
    for _, wk in h.groupby(["season", "season_type", "week"], sort=False):
        start = wk.kickoff_utc.min()
        past = done[done.kickoff_utc < start]
        if past.empty:
            continue
        rating, off, dfn = _ls_solve(past, teams)
        pos = h.index.get_indexer(wk.index)
        hi, ai = wk.home_id.map(idx).to_numpy(), wk.away_id.map(idx).to_numpy()
        out["home_ls"][pos], out["away_ls"][pos] = rating[hi], rating[ai]
        out["home_off"][pos], out["away_off"][pos] = off[hi], off[ai]
        out["home_def"][pos], out["away_def"][pos] = dfn[hi], dfn[ai]
    for c, v in out.items():
        h[c] = v
    h["ls_diff"] = h.home_ls - h.away_ls
    h["off_diff"] = h.home_off - h.away_off
    h["def_diff"] = h.home_def - h.away_def
    return h


def add_v2_ratings(g, refresh=False):
    """Compute the v2 ratings on 2021 onward and merge them onto the v1 rows by game_id."""
    h = load_cfb(download_first=True, refresh=refresh, seasons=WARMUP_SEASONS + SEASONS)
    h = h.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    h = add_ls_ratings(add_mov_elo(h))
    return g.merge(h[["game_id", *V2_RATING_COLS]], on="game_id", how="left")


def _team_game_table(h, refresh=False):
    """CFBD team-game stats joined to ESPN games (kickoff, season, team id). Games ESPN does not list are dropped,
    because their kickoff time is unknown."""
    from src import cfbd
    t = pd.DataFrame(cfbd.team_games(refresh=refresh))
    m = t.merge(h[["game_id", "season", "kickoff_utc", "home", "away", "home_id", "away_id"]], on="game_id")
    m["team_id"] = np.where(m.team == m.home, m.home_id, np.where(m.team == m.away, m.away_id, None))
    # a renamed school (App State, Tarleton...): it is the side the other row of the same game did not take
    for gid, grp in m[m.team_id.isna()].groupby("game_id"):
        taken = set(m.loc[(m.game_id == gid) & m.team_id.notna(), "team_id"])
        row = h[h.game_id == gid].iloc[0]
        left = [x for x in (row.home_id, row.away_id) if x not in taken]
        if len(grp) == 1 and len(left) == 1:
            m.loc[grp.index, "team_id"] = left[0]
    return m.dropna(subset=["team_id"])


def add_v3_stats(h, refresh=False):
    """Pre-game team efficiency stats on the history frame h (2021 onward), one value per team per ESPN week."""
    tg = _team_game_table(h, refresh)
    by_team = {tid: d.sort_values("kickoff_utc") for tid, d in tg.groupby("team_id")}
    season_mean = tg.groupby(["team_id", "season"])[V3_STATS].mean()
    vals = {c: np.full(len(h), np.nan) for c in V3_TEAM_COLS}
    for _, wk in h.groupby(["season", "season_type", "week"], sort=False):
        start, season = wk.kickoff_utc.min(), wk.season.iloc[0]
        cache = {}
        for side in ("home", "away"):
            for i, tid in zip(h.index.get_indexer(wk.index), wk[f"{side}_id"]):
                if tid not in cache:
                    d = by_team.get(tid)
                    cur = d[(d.season == season) & (d.kickoff_utc < start)][V3_STATS] if d is not None else None
                    prior = season_mean.loc[(tid, season - 1)] if (tid, season - 1) in season_mean.index else None
                    out = {}
                    for c in V3_STATS:
                        n = int(cur[c].notna().sum()) if cur is not None else 0
                        total = float(cur[c].sum()) if n else 0.0
                        if prior is not None and pd.notna(prior[c]):
                            out[c] = (total + PRIOR_GAMES * float(prior[c])) / (n + PRIOR_GAMES)
                        else:
                            out[c] = total / n if n else np.nan
                    cache[tid] = out
                for c in V3_STATS:
                    vals[f"{side}_{c}"][i] = cache[tid][c]
    for c, v in vals.items():
        h[c] = v
    hq, aq = -h.home_def_ppa, -h.away_def_ppa                         # defense quality: higher is better
    h["ppa_diff"] = (h.home_off_ppa - h.home_def_ppa) - (h.away_off_ppa - h.away_def_ppa)
    h["off_ppa_diff"] = h.home_off_ppa - h.away_off_ppa
    h["def_ppa_diff"] = hq - aq
    h["success_rate_diff"] = (h.home_off_sr - h.home_def_sr) - (h.away_off_sr - h.away_def_sr)
    h["explosiveness_diff"] = (h.home_off_expl - h.home_def_expl) - (h.away_off_expl - h.away_def_expl)
    h["havoc_diff"] = (h.home_def_havoc - h.home_off_havoc) - (h.away_def_havoc - h.away_off_havoc)
    h["matchup_home"] = h.home_off_ppa - aq
    h["matchup_away"] = h.away_off_ppa - hq
    h["plays_diff"] = h.home_plays - h.away_plays
    return h


def _haversine_mi(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def add_travel(g, h):
    """Away team's usual home stadium (its most used venue in non-neutral home games) to this game's venue."""
    st = pd.read_csv(ROOT / "data" / "stadiums.csv", dtype={"venue_id": str})
    coords = st.set_index("venue_id")[["lat", "lon"]]
    home_games = h[(h.neutral_site == 0) & h.venue_id.notna()]
    usual = home_games.groupby("home_id").venue_id.agg(lambda v: v.astype(str).mode().iloc[0])
    vid = g.venue_id.astype(str)
    glat, glon = vid.map(coords.lat), vid.map(coords.lon)
    avid = g.away_id.map(usual)
    alat, alon = avid.map(coords.lat), avid.map(coords.lon)
    g["away_travel_mi"] = _haversine_mi(alat, alon, glat, glon)
    g["tz_diff"] = (np.round(glon / 15) - np.round(alon / 15)).abs()
    return g


def add_v3_features(g, refresh=False):
    """Merge the v3 columns onto the v1 rows. Skipped (with a message) if the CFBD data cannot be had."""
    from src import cfbd
    try:
        h = load_cfb(download_first=False, seasons=WARMUP_SEASONS + SEASONS)
        h = h.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
        h = add_v3_stats(h, refresh)
    except cfbd.NoKey as e:
        print(f"v3 features skipped: {e}")
        return g
    g = g.merge(h[["game_id", *V3_TEAM_COLS, *[c for c in V3_NEW if c in h]]], on="game_id", how="left")
    g["wind_x_pass_diff"] = g.wind_mph * (g.home_pass_share - g.away_pass_share)
    return add_travel(g, h)


def build_dataset(refresh=False):
    games = load_cfb(download_first=True, refresh=refresh)
    stadiums = build_stadiums(games)
    g = get_weather(games, stadiums)
    g = g.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    g = add_elo(g)
    g = add_rest(g)
    g = add_qb(g)
    g = add_v2_ratings(g, refresh=refresh)
    g = add_v3_features(g, refresh=refresh)
    g["is_demo"] = g.game_id.isin(DEMO_GAME_IDS)
    (ROOT / "outputs").mkdir(exist_ok=True)
    g.to_csv(ROOT / "outputs" / "features.csv", index=False)
    return g
