# Backtest: v2 CFB margin model (v1 vs v2)

Same split as v1: trained on 1830 completed games from 2023-2024 (Ridge, alpha 1.0), tested walk-forward on 1835 completed games from 2025 and 2026 to date (last game 2026-12-06), betas fixed after training. 2021-2022 games were downloaded only to warm the ratings up; they are never trained or tested on. Every rating uses only games that kicked off before the game it describes. The four Dec 18-19, 2026 CFP games are held out.

## v1 vs v2

| Metric | v1 (5 features) | v2 (kept features) |
|---|---:|---:|
| Features | 5 | 4 |
| R-squared (train) | 0.142 | 0.359 |
| Adjusted R-squared (train) | 0.139 | 0.357 |
| Residual SD (train, points) | 20.24 | 17.49 |
| Test MAE (points) | 16.10 | 13.47 |
| Test Brier | 0.191 | 0.178 |
| Test log loss | 0.568 | 0.525 |
| Test winner picked | 71.2% | 72.4% |

| Test set | Games | v1 MAE | v2 MAE | v1 winner | v2 winner |
|---|---:|---:|---:|---:|---:|
| 2025 | 934 | 15.78 | 13.54 | 70.6% | 71.4% |
| 2026 to date | 901 | 16.44 | 13.40 | 71.9% | 73.4% |

Brier, log loss and winner picked score the straight-up win probability P(margin > 0), as in v1. Cover probability is still not scored: there are no historical spreads, and nothing fetches odds.

## Kept features

Intercept: 3.29 points.

| Feature | Beta | What it means |
|---|---:|---|
| mov_elo_diff | 0.0113 | points of home margin per 1 point of margin-aware Elo edge (home advantage included) |
| ls_diff | -7.3670 | not readable on its own: ls_diff is off_diff + def_diff to within a few hundredths of a point, so its large negative beta cancels most of the two positive ones (see the note) |
| off_diff | 8.1324 | read together with ls_diff: net 0.77 points of home margin per 1 point of offense edge |
| def_diff | 8.0610 | read together with ls_diff: net 0.69 points of home margin per 1 point of defense edge |

Note: on the training games, ls_diff and off_diff + def_diff correlate at 1.0000, and they differ by a standard deviation of only 0.011 points (the margin fit and the offense/defense fit are separate least-squares solves on the same games, and they give almost the same answer). The three betas are therefore one rating counted twice, and their large opposite values cancel. Without ls_diff the model is practically the same: adjusted R-squared 0.357, test MAE 13.52 (vs 0.357 and 13.47 with it). ls_diff stays only because the pruning rule keeps any feature that improves both numbers, however little; that small gain comes from a 0.01-point difference and is likely noise.

## Pruning

Started from all 12 candidates (v1's five plus mov_elo_diff, ls_diff, off_diff, def_diff, temp_f, precip_in, indoor). All 12 together: adjusted R-squared 0.368, test MAE 13.60. A feature was kept only if, against the same model without it, it raised adjusted R-squared on train AND lowered walk-forward MAE on test. Dropped, in order:

1. elo_diff: adjusted R-squared up (+0.0107 with it); test MAE not down (+0.128 points with it).
2. neutral_site: adjusted R-squared up (+0.0019 with it); test MAE not down (+0.029 points with it).
3. rest_diff: adjusted R-squared not up (-0.0000 with it); test MAE not down (+0.011 points with it).
4. qb_out: adjusted R-squared not up (-0.0004 with it); test MAE not down (-0.000 points with it).
5. precip_in: adjusted R-squared not up (-0.0004 with it); test MAE down (-0.000 points with it).
6. indoor: adjusted R-squared not up (-0.0004 with it); test MAE down (-0.001 points with it).
7. wind_mph: adjusted R-squared not up (-0.0003 with it); test MAE down (-0.004 points with it).
8. temp_f: adjusted R-squared not up (-0.0000 with it); test MAE down (-0.039 points with it).

Each new feature added to v1's five on its own (for scale):

| Added to v1 | Adjusted R-squared | Test MAE |
|---|---:|---:|
| mov_elo_diff | 0.227 | 14.90 |
| ls_diff | 0.367 | 13.58 |
| off_diff | 0.314 | 13.97 |
| def_diff | 0.310 | 14.34 |
| temp_f | 0.153 | 15.83 |
| precip_in | 0.139 | 16.10 |
| indoor | 0.139 | 16.10 |

## Data notes

- Missing values filled with the training mean: wind_mph 6.61 (1 train, 0 test games); temp_f 68.22 (82 train, 70 test games); precip_in 0.00 (82 train, 70 test games).
- Least-squares ratings use every completed game since 2021 with equal weight (as specified), recomputed before each ESPN week from games that kicked off before that week's first game. Teams with no earlier game get 0. off_diff and def_diff together carry nearly the same information as ls_diff.
- Test MAE was used to choose the kept features, so the v2 test MAE is slightly optimistic: the test seasons are no longer fully untouched. A clean check needs a season the selection never saw.
- qb_out is still 0 for every historical game.

## What moved R-squared and what did not

What moved it: margin-aware ratings, above all the least-squares rating ls_diff, which on its own lifts adjusted R-squared from 0.139 to 0.367 and cuts test MAE from 16.10 to 13.58 points, because v1's Elo only knew who won, not by how much. What barely moved it: margin-of-victory Elo helps but much less (0.227 on its own), and the weather columns (temp_f, precip_in, indoor) add little or nothing once the ratings are in. What it still is: a residual SD of 17.5 points, so a single game's margin stays very uncertain, and with no historical spreads nothing here shows an edge over the betting line.
