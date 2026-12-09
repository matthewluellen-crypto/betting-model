# Backtest: v1 CFB margin model

Trained on 1830 completed FBS games from 2023-2024 (Ridge, alpha=1.0). Tested walk-forward on 1835 completed games from 2025 and 2026 to date (last game 2026-12-06). Betas fixed after training; Elo updates game by game, using only results before kickoff. The four Dec 18-19, 2026 CFP games are held out.

## Fit (training, 2023-2024)

- R-squared: 0.142
- Residual SD: 20.24 points
- Intercept: 2.40 points

| Feature | Beta | Meaning |
|---|---:|---|
| elo_diff | 0.1399 | points of home margin per 1 Elo point of edge (home advantage already included); x100 gives points per 100 Elo |
| wind_mph | -0.2657 | points of home margin per 1 mph of kickoff wind; wind has no built-in direction for margin, so expect this near 0 |
| rest_diff | 0.1115 | points of home margin per extra day of rest the home team has over the away team |
| qb_out | 0.0000 | points of home margin when the home QB is out (+1) or the away QB is out (-1) |
| neutral_site | -1.2558 | points of home margin added when the game is at a neutral site, on top of Elo (which already drops home advantage there) |

## Results

| Test set | Model | Games | MAE (pts) | Brier | Log loss | Winner picked |
|---|---|---:|---:|---:|---:|---:|
| 2025 (reg + bowls) | Ridge (5 features) | 934 | 15.78 | 0.192 | 0.563 | 70.6% |
| 2026 to date | Ridge (5 features) | 901 | 16.44 | 0.191 | 0.574 | 71.9% |
| All test games | Ridge (5 features) | 1835 | 16.10 | 0.191 | 0.568 | 71.2% |
| All test games | Baseline: train mean margin | 1835 | 17.73 | 0.229 | 0.650 | 64.6% |

MAE is on the margin. Brier, log loss and winner picked are on the model's straight-up win probability (P(margin > 0)), not on cover probability.
Cover probability against the spread could not be scored: lines.csv has 0 backtest games with a spread filled in (it only holds the Dec 18-19 demo games), and v1 does not fetch odds. So this backtest says nothing yet about beating the market.

## Data notes

- Missing wind filled with the training mean (6.6 mph): 1 training games, 0 test games (see weather_note in outputs/features.csv).
- qb_out is 0 for every historical game (no QB news collected), so its beta is 0 and it has no effect in v1.
- FBS games only (FBS vs FBS and FBS vs FCS). Ratings start at 1500 in Aug 2023, so early 2023 rows have weak Elo.

## What worked and what did not

What worked: out of sample the model beat a predict-the-average baseline on every metric (MAE 16.10 vs 17.73 points, Brier 0.191 vs 0.229, winner picked 71.2% vs 64.6%), so Elo carries real signal. What did not: R-squared is only 0.14 and the residual SD is 20.2 points, because win/loss Elo with no margin of victory and a cold start at 1500 in 2023 separates teams poorly, so any single-game margin here is very uncertain. Untested: no historical spreads were available, so cover probability was never scored against the market, and the small wind and rest betas may be noise or confounding (windy games skew late season), so nothing in this backtest shows an edge over the betting line.
