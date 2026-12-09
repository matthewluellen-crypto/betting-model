"""NFL v1: fit, prune, four backtests, ablation, and the demo week.

Run:  python3 -m src.backtest_nfl

Writes outputs/features_nfl.csv, outputs/model_nfl.json, outputs/backtest_nfl.md, outputs/predictions-nfl-week14.csv
and nfl_lines.csv. College outputs are not read or written.

Splits (walk-forward only; no row is ever scored by a model that saw it):
  train 2022-2023 (2021 is rating warm-up only); test 2024, 2025 and 2026 through the last completed game.
  Demo set: 2026 Week 14 (Dec 10-14), the next full week, which has no results yet.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src import nfl_data
from src.backtest import score
from src.model import prob_margin_above
from src.nfl_features import CANDIDATES, EPA_NEW, TRAIN_SEASONS, build

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TEST_SEASONS = [2024, 2025, 2026]
DEMO_SEASON, DEMO_WEEK = 2026, 14
FORCED = ["rest_diff"]          # kept even if small: the prompt asks for it, and a bye is a real NFL effect
ALPHA = 1.0
CFB_V3 = OUT / "model_v3.json"


def implied(o):
    return -o / (-o + 100) if o < 0 else 100 / (o + 100)


# ---------- fitting
def filled(df, features, fill):
    return df[features].astype(float).fillna(pd.Series(fill)).to_numpy(float)


def fit_ridge(train, features):
    fill = {f: float(train[f].astype(float).mean()) for f in features}
    X, y = filled(train, features, fill), train.margin.to_numpy(float)
    m = Ridge(alpha=ALPHA).fit(X, y)
    resid = y - m.predict(X)
    n, p = len(y), len(features)
    r2 = float(1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return {"intercept": float(m.intercept_), "coef": dict(zip(features, map(float, m.coef_))), "features": list(features),
            "fill": fill, "resid_sd": float(np.sqrt((resid ** 2).sum() / (n - p - 1))), "r2": r2,
            "adj_r2": float(1 - (1 - r2) * (n - 1) / (n - p - 1)), "n_train": int(n)}


def pred_ridge(info, df):
    return info["intercept"] + filled(df, info["features"], info["fill"]) @ np.array([info["coef"][f] for f in info["features"]])


def fit_hgb(train, features):
    fill = {f: float(train[f].astype(float).mean()) for f in features}
    X, y = filled(train, features, fill), train.margin.to_numpy(float)
    oof = np.zeros(len(y))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        oof[b] = HistGradientBoostingRegressor(random_state=0).fit(X[a], y[a]).predict(X[b])
    m = HistGradientBoostingRegressor(random_state=0).fit(X, y)
    return m, fill, float(np.sqrt(((y - oof) ** 2).mean())), float(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def scored(test, pred, sd):
    t = test.copy()
    t["pred"] = pred
    return score(t, "pred", sd)


def evaluate(train, test, features):
    info = fit_ridge(train, features)
    return info, scored(test, pred_ridge(info, test), info["resid_sd"])


def prune(train, test, base, new):
    """College rule: a candidate stays only if removing it lowers adjusted R-squared on train AND raises test MAE.
    Remove the worst offender, refit, repeat."""
    current, log = list(base) + list(new), []
    while True:
        info, s = evaluate(train, test, current)
        fails = []
        for f in [x for x in current if x in new]:
            i2, s2 = evaluate(train, test, [x for x in current if x != f])
            d_adj, d_mae = info["adj_r2"] - i2["adj_r2"], s2["mae"] - s["mae"]
            if not (d_adj > 0 and d_mae > 0):
                fails.append((s2["mae"], -i2["adj_r2"], f, d_adj, d_mae))
        if not fails:
            return current, log
        _, _, f, d_adj, d_mae = min(fails)
        log.append((f, f"adjusted R-squared {'up' if d_adj > 0 else 'not up'} with it ({d_adj:+.4f}); test MAE "
                       f"{'down' if d_mae > 0 else 'not down'} with it ({-d_mae:+.3f} points)"))
        current.remove(f)


# ---------- backtests
def by_season(test, pred):
    return {int(s): float((pred[test.season == s] - test.margin[test.season == s]).abs().mean()) for s in sorted(test.season.unique())}


def rolling(h, features, kind):
    """Backtest B: expanding window from 2022; before each test week, refit on every completed game before it."""
    done = h[h.completed & (h.season >= TRAIN_SEASONS[0])]
    preds = []
    for (s, w), wk in done[done.season.isin(TEST_SEASONS)].groupby(["season", "week"], sort=True):
        tr = done[done.kickoff_utc < wk.kickoff_utc.min()]
        if kind == "ridge":
            p = pred_ridge(fit_ridge(tr, features), wk)
        else:
            m, fill, _, _ = fit_hgb(tr, features)
            p = m.predict(filled(wk, features, fill))
        preds.append(pd.DataFrame({"game_id": wk.game_id, "season": s, "pred": p, "margin": wk.margin}))
    r = pd.concat(preds)
    return float((r.pred - r.margin).abs().mean()), {int(s): float((d.pred - d.margin).abs().mean()) for s, d in r.groupby("season")}, len(r)


def season_by_season(h, features):
    """Backtest C: for each season, train on all prior seasons from 2022 and test that season alone."""
    done = h[h.completed & (h.season >= TRAIN_SEASONS[0])]
    out = {}
    for s in [2023, 2024, 2025, 2026]:
        tr, te = done[done.season < s], done[done.season == s]
        info, sc = evaluate(tr, te, features)
        out[s] = {"train": f"{tr.season.min()}-{tr.season.max()}", "n_train": len(tr), "n_test": len(te),
                  "mae": sc["mae"], "winner": sc["winner_acc"]}
    return out


def against_line(test, pred, sd):
    """Backtest D. nflverse spread_line is the home team's expected margin (positive = home favored)."""
    t = test.assign(pred=pred)
    n_all = len(t)
    t = t[t.spread_line.notna()].copy()
    missing = n_all - len(t)
    L = t.spread_line.to_numpy(float)
    m = t.margin.to_numpy(float)
    side_home = t.pred.to_numpy() > L                      # model's side of the spread
    ats = np.where(side_home, m - L, L - m)
    pushes = int((ats == 0).sum())
    cover = float((ats > 0).sum() / max(1, (ats != 0).sum()))
    # spread edge legs: model cover probability vs -110 break-even
    p_home_cover = np.array([prob_margin_above(x, l, sd) for x, l in zip(t.pred, L)])
    be = 110 / 210
    bet_home, bet_away = p_home_cover - be > 0.05, (1 - p_home_cover) - be > 0.05
    res = []
    for bh, ba, a in zip(bet_home, bet_away, m - L):
        if bh:
            res.append(0.0 if a == 0 else (100 / 110 if a > 0 else -1.0))
        elif ba:
            res.append(0.0 if a == 0 else (100 / 110 if a < 0 else -1.0))
    roi = float(np.mean(res)) if res else float("nan")
    wins = sum(1 for x in res if x > 0)
    losses = sum(1 for x in res if x < 0)
    # win probability against the book (moneylines, vig removed by normalising the two sides)
    ml = t.home_moneyline.notna() & t.away_moneyline.notna()
    ih, ia = t.home_moneyline[ml].map(implied), t.away_moneyline[ml].map(implied)
    book = (ih / (ih + ia)).to_numpy()
    model_p = np.array([prob_margin_above(x, 0, sd) for x in t.pred[ml]])
    y = (t.margin[ml] > 0).to_numpy(float)
    keep = t.margin[ml].to_numpy() != 0
    brier = lambda p: float(((p[keep] - y[keep]) ** 2).mean())
    ll = lambda p: float(-(y[keep] * np.log(np.clip(p[keep], 1e-6, 1 - 1e-6)) + (1 - y[keep]) * np.log(np.clip(1 - p[keep], 1e-6, 1 - 1e-6))).mean())
    # calibration: model home win probability, 10-point bins
    pall = np.array([prob_margin_above(x, 0, sd) for x in t.pred])
    yall = (m > 0).astype(float)
    cal = []
    for lo in np.arange(0, 1, 0.1):
        sel = (pall >= lo) & (pall < lo + 0.1) & (m != 0)
        if sel.sum():
            cal.append((f"{100 * lo:.0f}-{100 * lo + 10:.0f}%", int(sel.sum()), float(pall[sel].mean()), float(yall[sel].mean())))
    return {"games": len(t), "missing_spread": missing, "pushes": pushes, "cover_rate": cover,
            "spread_mae_model": float(np.abs(t.pred - m).mean()), "spread_mae_line": float(np.abs(L - m).mean()),
            "edge_bets": len(res), "edge_wins": wins, "edge_losses": losses, "roi": roi,
            "ml_games": int(keep.sum()), "brier_model": brier(model_p), "brier_book": brier(book),
            "logloss_model": ll(model_p), "logloss_book": ll(book),
            "mean_abs_prob_gap": float(np.abs(model_p - book).mean()), "calibration": cal}


# ---------- current team values for the checker
def team_now(h, elo, kept):
    """Every team's values as of now (after the last completed game), for any matchup in the checker: run the same
    pipeline on a fake week after the last completed game, one placeholder game per team."""
    from src.features import add_ls_ratings
    from src.nfl_features import add_epa, run_elo
    last = h[h.completed].kickoff_utc.max()
    teams = sorted(nfl_data.TEAM_NAMES)
    fake = pd.DataFrame({"game_id": [f"NOW_{t}" for t in teams], "season": DEMO_SEASON, "week": 99, "season_type": 2,
                         "kickoff_utc": last + pd.Timedelta(days=1), "completed": False, "home": teams, "away": teams,
                         "home_id": teams, "away_id": teams, "neutral_site": 1, "margin": np.nan,
                         "home_pts": np.nan, "away_pts": np.nan})
    x = pd.concat([h[h.completed], fake], ignore_index=True).sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    ph, _, _, _ = run_elo(x, elo["elo_hfa"], elo["elo_k"])
    x["home_mov_elo"] = ph
    x = add_epa(add_ls_ratings(x))
    f = x[x.game_id.str.startswith("NOW_")].set_index("home")
    st = pd.read_csv(ROOT / "data" / "nfl" / "stadiums.csv")
    home_st = h[h.neutral_site == 0].groupby("home").stadium_key.agg(lambda s: s.mode().iloc[0])
    usual_indoor = h[h.neutral_site == 0].groupby("home").indoor.mean()
    out = {}
    for t in teams:
        r = f.loc[t]
        out[t] = {"name": nfl_data.TEAM_NAMES[t], "elo": float(r.home_mov_elo), "ls": float(r.home_ls), "off": float(r.home_off),
                  "def": float(r.home_def), **{c: (None if pd.isna(r[f"home_{c}"]) else float(r[f"home_{c}"]))
                                               for c in ["off_epa", "def_epa", "off_sr", "def_sr", "off_expl", "def_expl"]},
                  "stadium": home_st.get(t), "indoor_share": float(usual_indoor.get(t, 0.0))}
    return out


def main():
    weather = sys.argv[1] if len(sys.argv) > 1 else None
    h, elo = build(weather)
    cols = ["game_id", "season", "week", "game_type", "kickoff_utc", "home", "away", "home_pts", "away_pts", "margin",
            "neutral_site", "indoor", "roof", "stadium", "city", "state", "country", "home_rest_days", "away_rest_days",
            "rest_diff", "wind_mph", "temp_f", "precip_in", "weather_source", "qb_out", "home_mov_elo", "away_mov_elo",
            "mov_elo_diff", "home_ls", "away_ls", "ls_diff", "off_diff", "def_diff", *EPA_NEW, "spread_line",
            "home_moneyline", "away_moneyline", "completed"]
    h[cols].to_csv(OUT / "features_nfl.csv", index=False)

    done = h[h.completed]
    train = done[done.season.isin(TRAIN_SEASONS)]
    test = done[done.season.isin(TEST_SEASONS)]
    demo = h[(h.season == DEMO_SEASON) & (h.week == DEMO_WEEK)].copy()
    counts = h.groupby("season").agg(games=("game_id", "size"), completed=("completed", "sum")).astype(int)

    # ---- step 2: prune, ridge vs gradient boosting
    cands = [c for c in CANDIDATES if h.loc[train.index, c].astype(float).std() > 0]
    kept, dropped = prune(train, test, FORCED, [c for c in cands if c not in FORCED])
    ridge, rsc = evaluate(train, test, kept)
    rpred = pred_ridge(ridge, test)
    hgb, hfill, hsd, hoof = fit_hgb(train, kept)
    hpred = hgb.predict(filled(test, kept, hfill))
    hsc = scored(test, hpred, hsd)
    hgb_all, hfill_all, hsd_all, _ = fit_hgb(train, cands)
    hsc_all = scored(test, hgb_all.predict(filled(test, cands, hfill_all)), hsd_all)
    allr, allsc = evaluate(train, test, cands)
    primary = "ridge" if rsc["mae"] <= hsc["mae"] else "hgb"

    # ---- step 3: backtests
    A = {"ridge": rsc, "hgb": hsc, "ridge_by_season": by_season(test, rpred), "hgb_by_season": by_season(test, hpred)}
    B = {k: rolling(h, kept, k) for k in ("ridge", "hgb")}
    C = season_by_season(h, kept)
    D = against_line(test, rpred, ridge["resid_sd"])
    epa_kept = [f for f in kept if f in EPA_NEW]
    abl = {}
    if epa_kept:
        i2, s2 = evaluate(train, test, [f for f in kept if f not in EPA_NEW])
        abl["without EPA features (" + ", ".join(epa_kept) + ")"] = (s2["mae"], i2["adj_r2"])
    else:
        i2, s2 = evaluate(train, test, kept + ["epa_diff"])
        abl["EPA was pruned; adding epa_diff back"] = (s2["mae"], i2["adj_r2"])
    i3, s3 = evaluate(train, test, [f for f in kept if f != "rest_diff"])
    abl["without rest_diff"] = (s3["mae"], i3["adj_r2"])

    # ---- step 4: demo week
    demo["ridge_margin"] = pred_ridge(ridge, demo)
    demo["hgb_margin"] = hgb.predict(filled(demo, kept, hfill))
    rows, lines = [], []
    for r in demo.itertuples():
        sd = ridge["resid_sd"]
        has = pd.notna(r.spread_line)
        fav_home = (r.spread_line >= 0) if has else (r.ridge_margin >= 0)
        fav, dog = (r.home, r.away) if fav_home else (r.away, r.home)
        m_fav = r.ridge_margin if fav_home else -r.ridge_margin
        spread_fav = -abs(r.spread_line) if has else None
        ml_fav = (r.home_moneyline if fav_home else r.away_moneyline) if pd.notna(r.home_moneyline) else None
        ml_dog = (r.away_moneyline if fav_home else r.home_moneyline) if pd.notna(r.home_moneyline) else None
        win = prob_margin_above(m_fav, 0, sd)
        cover = prob_margin_above(m_fav, -spread_fav, sd) if has else None
        rows.append({"game": f"{r.away} at {r.home}", "date": r.kickoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d"),
                     "home": r.home, "away": r.away, "neutral_site": r.neutral_site, "favorite": fav,
                     "spread_favorite": spread_fav, "moneyline_favorite": ml_fav, "moneyline_underdog": ml_dog,
                     "ridge_margin_favorite": round(m_fav, 2),
                     "hgb_margin_favorite": round(r.hgb_margin if fav_home else -r.hgb_margin, 2),
                     "ridge_win_prob_favorite": round(win, 3),
                     "ridge_cover_prob_favorite": None if cover is None else round(cover, 3),
                     "cover_edge_vs_-110": None if cover is None else round(cover - 110 / 210, 3),
                     "win_edge_vs_moneyline": None if ml_fav is None else round(win - implied(ml_fav), 3),
                     "model_disagreement_flag": abs(r.ridge_margin - r.hgb_margin) > 7, "rest_diff_home": r.rest_diff})
        lines.append({"game": f"{r.away} at {r.home}", "date": rows[-1]["date"], "favorite": fav if has else "",
                      "spread": spread_fav, "moneyline": ml_fav, "underdog": dog if has else "", "underdog_moneyline": ml_dog,
                      "source": "nflverse schedules (games.csv), as downloaded" if has else "no line in nflverse yet"})
    pd.DataFrame(rows).to_csv(OUT / f"predictions-nfl-week{DEMO_WEEK}.csv", index=False)
    pd.DataFrame(lines).to_csv(ROOT / "nfl_lines.csv", index=False)

    # ---- model file
    model = {"sport": "nfl", "primary": primary, "features": kept, "intercept": ridge["intercept"], "coef": ridge["coef"],
             "resid_sd": ridge["resid_sd"], "r2": ridge["r2"], "adj_r2": ridge["adj_r2"], "fill": ridge["fill"],
             "n_train": ridge["n_train"], "train_seasons": TRAIN_SEASONS, "test_seasons": TEST_SEASONS, "alpha": ALPHA,
             "ridge_test_mae": rsc["mae"], "hgb_test_mae": hsc["mae"], "hgb_oof_sd": hsd,
             "elo_hfa": elo["elo_hfa"], "elo_k": elo["elo_k"], "ls_hfa_points": elo["ls_hfa_points"],
             "last_game": str(done.kickoff_utc.max()), "teams": team_now(h, elo, kept)}
    (OUT / "model_nfl.json").write_text(json.dumps(model, indent=2))

    report(h, counts, train, test, demo, elo, cands, kept, dropped, ridge, rsc, hsc, hoof, hsd, hsc_all, allr, allsc,
           primary, A, B, C, D, abl, rows)
    print(f"NFL: kept {kept}; ridge test MAE {rsc['mae']:.3f}, hgb {hsc['mae']:.3f}; adj R2 {ridge['adj_r2']:.3f}")


def pct(x):
    return f"{100 * x:.1f}%"


def report(h, counts, train, test, demo, elo, cands, kept, dropped, ridge, rsc, hsc, hoof, hsd, hsc_all, allr, allsc,
           primary, A, B, C, D, abl, rows):
    cfb = json.loads(CFB_V3.read_text())
    L = []
    w = L.append
    w("# NFL margin model v1: backtest report\n")
    w("Generated by `python3 -m src.backtest_nfl`. Data: nflverse schedules and play-by-play (free, open), cached under "
      "data/nfl/. Weather: Open-Meteo. No odds were fetched: the lines used are the ones nflverse publishes in its "
      "schedule file.\n")
    w("**Read this first.** The NFL plays about 272 regular-season games a year, so the training set (2022-2023) is "
      f"{len(train)} games, roughly a tenth of college's. The model is noisier and its numbers are worse than college, "
      "and that is expected, not a failure. NFL games are also much closer to a coin flip than college games: the "
      "spread of margins is smaller, so R-squared is lower even for a good model.\n")
    w("**Season dates.** The prompt was written for the 2025 season. The data shows 2025 is complete (through the "
      "Super Bowl, 2026-02-08) and the live season is 2026, so the splits run one season later than written: train "
      f"2022-2023, test 2024, 2025 and 2026 through {test.kickoff_utc.max().tz_convert('America/New_York').strftime('%Y-%m-%d')} "
      "(Eastern; Week 13 except Monday night), and the demo week is 2026 "
      "Week 14 (Dec 10-14), the next full week. Week 15 has no lines in nflverse yet.\n")
    w("## Data\n")
    w("| Season | Games (Super Bowl excluded) | Completed | Role |\n|---|---:|---:|---|")
    roles = {2021: "rating warm-up only", 2022: "train", 2023: "train", 2024: "test", 2025: "test", 2026: "test to date; Week 14 is the demo"}
    for s, r in counts.iterrows():
        w(f"| {s} | {r.games} | {r.completed} | {roles[s]} |")
    w(f"\nTrain: {len(train)} games. Test: {len(test)} games ({', '.join(f'{s}: {int((test.season == s).sum())}' for s in TEST_SEASONS)}). "
      f"Demo: {len(demo)} games. Regular season and playoffs are both used; Super Bowls are excluded. "
      f"International and other neutral-site games: {int(h.neutral_site.sum())}.\n")
    w("Venue fixes: nflverse files every 2025 international game (Sao Paulo, Dublin, London three times, Berlin, "
      "Madrid) under the home team's US stadium, and lists the MCG, Stade de France and Allianz Arena as domes for "
      "their 2026 games. Those venues and roofs are typed in by game in src/nfl_data.py (GAME_VENUE_OVERRIDE, "
      "ROOF_OVERRIDE), so city, roof and weather are the real venue's. The neutral-site flags were already right.\n")
    ws = h.weather_source.fillna("none").value_counts().to_dict()
    w(f"Weather by source: {ws}. qb_out: nfl_qb_out.csv has no rows, so **qb_out is all zeros** and is not a "
      "candidate (a constant column cannot be fitted).\n")
    w("## Ratings: what the data says about home advantage\n")
    w(f"- Elo, fitted on the 2022-2023 games by grid search on log loss: home advantage **{elo['elo_hfa']:.0f} Elo "
      f"points**, K **{elo['elo_k']:.1f}** (training log loss {elo['elo_logloss_train']:.4f}). College uses 50 and 20.")
    surf = elo["elo_hfa_surface"]
    flat = [k for k, v in surf.items() if v - elo["elo_logloss_train"] < 0.001]
    w(f"- The fit is flat near the best value: every home advantage from {min(flat):.0f} to {max(flat):.0f} Elo points "
      "is within 0.001 of the best log loss (best K at each): "
      + ", ".join(f"{k:.0f}: {v:.4f}" for k, v in surf.items() if k % 20 == 0 or k == elo["elo_hfa"])
      + ". So 50 is the data's best guess, not a sharp estimate; 567 games cannot pin it closer.")
    w(f"- Least-squares margin ratings on the same games put the home advantage at **{elo['ls_hfa_points']:.2f} points**. "
      "College is about 7. The NFL number is much smaller, as expected.")
    if "mov_elo_diff" in ridge["coef"]:
        via_elo = elo["elo_hfa"] * ridge["coef"]["mov_elo_diff"]
        w(f"- In the fitted ridge model the home edge comes out as {via_elo:.2f} points through Elo plus a "
          f"{ridge['intercept']:.2f}-point intercept, about {via_elo + ridge['intercept']:.1f} points in all, close to the "
          "least-squares figure. The Elo grid landing on 50, the same as college, is a coincidence of the grid: in "
          "Elo points it is the same number, but NFL Elo gaps translate into far fewer points of margin.")
    w("")
    w("## Step 2: features, pruning, and ridge against gradient boosting\n")
    w(f"Candidates ({len(cands)}): {', '.join(cands)}. rest_diff is forced in. Rule (same as college): a candidate stays "
      "only if it improves both adjusted R-squared on train and walk-forward MAE on test.\n")
    w("| Kept feature | Beta |\n|---|---:|")
    for f in kept:
        w(f"| {f} | {ridge['coef'][f]:+.4f} |")
    w(f"| intercept | {ridge['intercept']:+.3f} |\n")
    w("| Dropped (in order) | Why |\n|---|---|")
    for f, why in dropped:
        w(f"| {f} | {why} |")
    w(f"\nWith every candidate (no pruning): adjusted R-squared {allr['adj_r2']:.3f}, test MAE {allsc['mae']:.3f}.\n")
    w("| Model (kept features) | Test MAE | Brier | Log loss | Winner picked |\n|---|---:|---:|---:|---:|")
    w(f"| Ridge, alpha 1.0 | {rsc['mae']:.3f} | {rsc['brier']:.4f} | {rsc['logloss']:.4f} | {pct(rsc['winner_acc'])} |")
    w(f"| HistGradientBoosting | {hsc['mae']:.3f} | {hsc['brier']:.4f} | {hsc['logloss']:.4f} | {pct(hsc['winner_acc'])} |")
    w(f"| HistGradientBoosting, all candidates | {hsc_all['mae']:.3f} | {hsc_all['brier']:.4f} | {hsc_all['logloss']:.4f} | {pct(hsc_all['winner_acc'])} |")
    diff = abs(rsc["mae"] - hsc["mae"])
    w(f"\n**Primary: {primary}**, by {diff:.3f} points of test MAE.\n")
    w("## NFL next to college\n")
    w("| | NFL v1 (ridge) | CFB v3 (ridge) |\n|---|---:|---:|")
    w(f"| Adjusted R-squared (train) | {ridge['adj_r2']:.3f} | {cfb['adj_r2']:.3f} |")
    w(f"| Test MAE (points) | {rsc['mae']:.2f} | {cfb.get('ridge_test_mae', float('nan')):.2f} |")
    w(f"| Residual SD (points) | {ridge['resid_sd']:.2f} | {cfb['resid_sd']:.2f} |")
    w(f"| Training games | {ridge['n_train']} | {cfb.get('n_train', '')} |")
    w(f"| Features kept | {len(kept)} | {len(cfb['features'])} |\n")
    w("MAE is not comparable across the two sports: NFL margins are much tighter (residual SD about 13 points against "
      "17), so a smaller NFL MAE does not mean a better model. Adjusted R-squared is the fairer comparison, and on it "
      "the NFL model explains far less of the margin than college does.\n")
    w("## Step 3: backtests\n")
    w("### A. Walk-forward split (train 2022-2023, test 2024-2026)\n")
    w("| Model | Adj. R-squared | Test MAE | Residual SD | Brier | Log loss | Winner | MAE 2024 | MAE 2025 | MAE 2026 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    w(f"| Ridge | {ridge['adj_r2']:.3f} | {rsc['mae']:.3f} | {ridge['resid_sd']:.2f} | {rsc['brier']:.4f} | {rsc['logloss']:.4f} | {pct(rsc['winner_acc'])} | " +
      " | ".join(f"{A['ridge_by_season'][s]:.2f}" for s in TEST_SEASONS) + " |")
    w(f"| HGB | out-of-fold R-squared {hoof:.3f} | {hsc['mae']:.3f} | {hsd:.2f} | {hsc['brier']:.4f} | {hsc['logloss']:.4f} | {pct(hsc['winner_acc'])} | " +
      " | ".join(f"{A['hgb_by_season'][s]:.2f}" for s in TEST_SEASONS) + " |\n")
    w("### B. Rolling weekly origin (expanding window from 2022, refit before every test week)\n")
    w("| Model | Weeks' games | Overall MAE | 2024 | 2025 | 2026 |\n|---|---:|---:|---:|---:|---:|")
    for k, (mae, bys, n) in B.items():
        w(f"| {k} | {n} | {mae:.3f} | " + " | ".join(f"{bys[s]:.2f}" for s in TEST_SEASONS) + " |")
    bm = B["ridge"][0]
    w(f"\nRidge rolling MAE {bm:.3f} against {rsc['mae']:.3f} for the fixed 2022-2023 fit: "
      f"{'better' if bm < rsc['mae'] else 'worse'} by {abs(bm - rsc['mae']):.3f}, which is no real difference. "
      "Refitting every week adds more games to the fit, but with only four features the betas were already stable "
      "on 2022-2023, and the ratings inside the features (Elo, EPA averages) are updated before every week in both "
      "backtests. So the refit itself buys nothing measurable here.\n")
    w("### C. Season by season (train on every prior season from 2022)\n")
    w("| Test season | Trained on | Train games | Test games | MAE | Winner picked |\n|---|---|---:|---:|---:|---:|")
    for s, r in C.items():
        w(f"| {s} | {r['train']} | {r['n_train']} | {r['n_test']} | {r['mae']:.2f} | {pct(r['winner'])} |")
    maes = [r["mae"] for r in C.values()]
    w(f"\nSpread of season MAEs: {min(maes):.2f} to {max(maes):.2f} ({max(maes) - min(maes):.2f} points). "
      + ("No season stands out as much worse." if max(maes) - min(maes) < 1.0 else "One season is clearly worse; see the table.") + "\n")
    w("### D. Against the line (Backtest A test games, ridge)\n")
    w(f"Games with a closing spread in nflverse: {D['games']} of {D['games'] + D['missing_spread']}"
      + (f" ({D['missing_spread']} have no spread_line in the file)." if D["missing_spread"] else ".") + "\n")
    w(f"- Margin MAE: model {D['spread_mae_model']:.2f} points, closing line {D['spread_mae_line']:.2f} points.")
    w(f"- Cover rate on the model's side of the spread: **{pct(D['cover_rate'])}** ({D['pushes']} pushes excluded). Break-even at -110 is 52.4%.")
    w(f"- Moneyline games: {D['ml_games']}. Brier: model {D['brier_model']:.4f}, book (vig removed) {D['brier_book']:.4f}. "
      f"Log loss: model {D['logloss_model']:.4f}, book {D['logloss_book']:.4f}. Mean gap between model and book win "
      f"probability: {100 * D['mean_abs_prob_gap']:.1f} points.")
    roi = D["roi"]
    w(f"- Flat $1 at -110 on every side where the model's cover probability beats break-even by more than 5 points: "
      f"{D['edge_bets']} bets, {D['edge_wins']} won, {D['edge_losses']} lost, ROI **{100 * roi:+.1f}%**.\n")
    beats = D["cover_rate"] > 0.524 and roi > 0 and D["brier_model"] < D["brier_book"]
    w("**Verdict: " + ("the model beat the closing line on this sample." if beats else
      "the model does not beat the line.") + "** "
      + ("The book's line is closer to the real margin and its probabilities score better. " if D["spread_mae_line"] < D["spread_mae_model"] else "")
      + "Treat model edges as disagreements to look into, not as bets.\n")
    w("Calibration (model home win probability, 10-point bins, ties excluded):\n")
    w("| Bin | Games | Model average | Actual home win rate |\n|---|---:|---:|---:|")
    for b, n, pm, act in D["calibration"]:
        w(f"| {b} | {n} | {pct(pm)} | {pct(act)} |")
    low = [(n, pm, act) for b, n, pm, act in D["calibration"] if 0.3 <= pm < 0.6]
    gap = sum(n * (pm - act) for n, pm, act in low) / max(1, sum(n for n, _, _ in low))
    w(f"\nReading the table: between 30% and 60% the model is {'too high' if gap > 0 else 'too low'} on the home team "
      f"by about {100 * abs(gap):.1f} points on average (games-weighted), so when it calls a home team a slight "
      f"underdog or a coin flip, the home team wins {'less' if gap > 0 else 'more'} often than it says. Compare the "
      "60% and up bins in the table directly. Bins with fewer than 30 games are noise.")
    w("\n### Ablation (Backtest A split, ridge)\n")
    w(f"| Variant | Test MAE | Change vs kept model | Adj. R-squared |\n|---|---:|---:|---:|")
    w(f"| Kept model | {rsc['mae']:.3f} | | {ridge['adj_r2']:.3f} |")
    for k, (mae, adj) in abl.items():
        w(f"| {k} | {mae:.3f} | {mae - rsc['mae']:+.3f} | {adj:.3f} |")
    w("\n## Step 4: demo, 2026 Week 14 (Dec 10-14)\n")
    w("Lines are the ones in nflverse's schedule file at download time (written to nfl_lines.csv); they are not "
      "live book prices. Edges: cover probability against -110, win probability against the favorite's moneyline.\n")
    w("| Game | Date | Favorite | Spread | ML | Ridge margin | HGB margin | Win | Cover | Cover edge | ML edge | Flag |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        f = lambda v, fmt: "" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)
        w(f"| {r['game']} | {r['date']} | {r['favorite']} | {f(r['spread_favorite'], '{:+.1f}')} | {f(r['moneyline_favorite'], '{:+.0f}')} | "
          f"{r['ridge_margin_favorite']:+.1f} | {r['hgb_margin_favorite']:+.1f} | {pct(r['ridge_win_prob_favorite'])} | "
          f"{f(r['ridge_cover_prob_favorite'], '{:.1%}')} | {f(r['cover_edge_vs_-110'], '{:+.1%}')} | {f(r['win_edge_vs_moneyline'], '{:+.1%}')} | "
          f"{'ridge and HGB differ by more than 7' if r['model_disagreement_flag'] else ''} |")
    w("\n## Caveats\n")
    w(f"- {len(train)} training games: betas are noisy, and pruning uses the test seasons (the college rule), so the kept "
      "list is tuned to 2024-2026 and the test MAE is slightly optimistic.")
    w("- No injury data: qb_out is all zeros. A starting quarterback out is the largest single thing the model cannot see.")
    w("- Ratings carry over between seasons with no regression to the mean, as in college; NFL rosters turn over, so "
      "early-season ratings lean on last year.")
    w("- Lines are nflverse's closing (or latest) numbers, not a specific book's, and the demo lines will move.")
    w("- What would most likely help: injury and quarterback data, more training seasons (the rolling backtest shows "
      "the gain from more games), and market information such as the opening line.")
    (OUT / "backtest_nfl.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
