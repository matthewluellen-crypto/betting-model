"""Fit on 2023-2024, then walk forward through 2025 and 2026 to date.

Betas stay fixed after the 2023-2024 fit. Elo updates game by game in
kickoff order, so each prediction uses only results from before kickoff.
The Dec 18-19, 2026 CFP games are excluded (demo set).

Run from the project folder:  python3 -m src.backtest  [--refresh]
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import model
from src.features import FEATURES, build_dataset

ROOT = Path(__file__).resolve().parent.parent
TEST_SEASONS = [2025, 2026]

BETA_TEXT = {
    "elo_diff": "points of home margin per 1 Elo point of edge (home advantage already included); x100 gives points per 100 Elo",
    "wind_mph": "points of home margin per 1 mph of kickoff wind; wind has no built-in direction for margin, so expect this near 0",
    "rest_diff": "points of home margin per extra day of rest the home team has over the away team",
    "qb_out": "points of home margin when the home QB is out (+1) or the away QB is out (-1)",
    "neutral_site": "points of home margin added when the game is at a neutral site, on top of Elo (which already drops home advantage there)",
}


def score(df, pred_col, sd):
    p = np.array([model.prob_margin_above(m, 0.0, sd) for m in df[pred_col]])
    y = (df.margin > 0).astype(float).to_numpy()
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "games": len(df),
        "mae": float((df[pred_col] - df.margin).abs().mean()),
        "brier": float(((p - y) ** 2).mean()),
        "logloss": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
        "winner_acc": float(((p > 0.5) == (y == 1)).mean()),
    }


def lines_scored(test):
    path = ROOT / "lines.csv"
    if not path.exists():
        return 0
    lines = pd.read_csv(path).dropna(subset=["spread"])
    keys = set(test.home) | set(test.away)
    return sum(1 for r in lines.itertuples() if str(r.favorite) in keys and r.date in set(test.kickoff_et_date))


def main():
    refresh = "--refresh" in sys.argv
    g = build_dataset(refresh=refresh)
    done = g[g.completed & ~g.is_demo].copy()

    train = done[done.season.isin(model.TRAIN_SEASONS)].copy()
    wind_fill = float(train.wind_mph.mean())
    n_wind_missing_train = int(train.wind_mph.isna().sum())
    for d in (train, done):
        d["wind_mph"] = d.wind_mph.fillna(wind_fill)
    info = model.fit(train)
    info["wind_fill"] = wind_fill
    model.MODEL_PATH.write_text(pd.Series(info).to_json(indent=2))

    test = done[done.season.isin(TEST_SEASONS)].copy()
    n_wind_missing_test = int(g[g.completed & ~g.is_demo & g.season.isin(TEST_SEASONS)].wind_mph.isna().sum())
    test["pred"] = model.predict(info, test)
    test["base"] = float(train.margin.mean())
    test["kickoff_et_date"] = test.kickoff_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    sd = info["resid_sd"]
    rows = []
    for label, sub in [("2025 (reg + bowls)", test[test.season == 2025]),
                       ("2026 to date", test[test.season == 2026]),
                       ("All test games", test)]:
        rows.append({"set": label, "model": "Ridge (5 features)", **score(sub, "pred", sd)})
    rows.append({"set": "All test games", "model": "Baseline: train mean margin",
                 **score(test, "base", sd)})
    res = pd.DataFrame(rows)
    n_lines = lines_scored(test)
    test[["game_id", "season", "kickoff_utc", "home", "away", "neutral_site", *FEATURES,
          "margin", "pred"]].to_csv(ROOT / "outputs" / "backtest_games.csv", index=False)

    def f(x, d=3):
        return f"{x:.{d}f}"

    md = ["# Backtest: v1 CFB margin model", "",
          f"Trained on {info['n_train']} completed FBS games from 2023-2024 (Ridge, alpha={info['alpha']}). "
          f"Tested walk-forward on {len(test)} completed games from 2025 and 2026 to date "
          f"(last game {test.kickoff_utc.max():%Y-%m-%d}). Betas fixed after training; Elo updates game by game, "
          "using only results before kickoff. The four Dec 18-19, 2026 CFP games are held out.", "",
          "## Fit (training, 2023-2024)", "",
          f"- R-squared: {f(info['r2'])}",
          f"- Residual SD: {f(info['resid_sd'], 2)} points",
          f"- Intercept: {f(info['intercept'], 2)} points", "",
          "| Feature | Beta | Meaning |", "|---|---:|---|"]
    md += [f"| {k} | {info['coef'][k]:.4f} | {BETA_TEXT[k]} |" for k in FEATURES]
    md += ["", "## Results", "",
           "| Test set | Model | Games | MAE (pts) | Brier | Log loss | Winner picked |",
           "|---|---|---:|---:|---:|---:|---:|"]
    md += [f"| {r.set} | {r.model} | {r.games} | {f(r.mae, 2)} | {f(r.brier)} | {f(r.logloss)} | {r.winner_acc:.1%} |"
           for r in res.itertuples()]
    md += ["",
           "MAE is on the margin. Brier, log loss and winner picked are on the model's straight-up win "
           "probability (P(margin > 0)), not on cover probability.",
           f"Cover probability against the spread could not be scored: lines.csv has {n_lines} backtest games "
           "with a spread filled in (it only holds the Dec 18-19 demo games), and v1 does not fetch odds. "
           "So this backtest says nothing yet about beating the market.", "",
           "## Data notes", "",
           f"- Missing wind filled with the training mean ({wind_fill:.1f} mph): {n_wind_missing_train} training games, "
           f"{n_wind_missing_test} test games (see weather_note in outputs/features.csv).",
           "- qb_out is 0 for every historical game (no QB news collected), so its beta is 0 and it has no effect in v1.",
           "- FBS games only (FBS vs FBS and FBS vs FCS). Ratings start at 1500 in Aug 2023, so early 2023 rows have weak Elo.",
           "", "## What worked and what did not", "", "SUMMARY_PLACEHOLDER", ""]
    allm = res[(res.set == "All test games") & (res.model != "Baseline: train mean margin")].iloc[0]
    base = res[res.model == "Baseline: train mean margin"].iloc[0]
    summary = (
        f"What worked: out of sample the model beat a predict-the-average baseline on every metric "
        f"(MAE {allm.mae:.2f} vs {base.mae:.2f} points, Brier {allm.brier:.3f} vs {base.brier:.3f}, "
        f"winner picked {allm.winner_acc:.1%} vs {base.winner_acc:.1%}), so Elo carries real signal. "
        f"What did not: R-squared is only {info['r2']:.2f} and the residual SD is {info['resid_sd']:.1f} points, "
        "because win/loss Elo with no margin of victory and a cold start at 1500 in 2023 separates teams poorly, "
        "so any single-game margin here is very uncertain. "
        "Untested: no historical spreads were available, so cover probability was never scored against the market, "
        "and the small wind and rest betas may be noise or confounding (windy games skew late season), "
        "so nothing in this backtest shows an edge over the betting line."
    )
    md = [summary if x == "SUMMARY_PLACEHOLDER" else x for x in md]
    (ROOT / "outputs" / "backtest.md").write_text("\n".join(md))
    print(res.to_string(index=False))
    print(pd.Series(info).to_string())


if __name__ == "__main__":
    main()
