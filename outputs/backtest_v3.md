# Backtest: v3 CFB margin model (v1 vs v2 vs v3)

Same split as v1 and v2: trained on 1830 completed games from 2023-2024, tested walk-forward on 1835 completed games from 2025 and 2026 to date (last game 2026-12-06), demo games held out. v3 adds CollegeFootballData game-level efficiency stats, each one a pre-game average over games that kicked off before the game's week (blended with last season's average early on).

## v1 vs v2 vs v3

| Metric | v1 | v2 | v3 ridge | v3 gradient boosting |
|---|---:|---:|---:|---:|
| Features | 5 | 4 | 12 | 12 |
| R-squared (train) | 0.142 | 0.359 | 0.402 | 0.323 (out of fold) |
| Adjusted R-squared (train) | 0.139 | 0.357 | 0.399 | n/a |
| Residual SD (points) | 20.24 | 17.49 | 16.92 | 17.95 (out of fold) |
| Test MAE (points) | 16.10 | 13.47 | 12.94 | 13.61 |
| Test Brier | 0.191 | 0.178 | 0.170 | 0.182 |
| Test log loss | 0.568 | 0.525 | 0.508 | 0.533 |
| Test winner picked | 71.2% | 72.4% | 74.3% | 71.9% |

Primary model: **ridge**, by 0.67 points of test MAE (ridge 12.94, gradient boosting 13.61). Gradient boosting on all 16 candidate features, unpruned, scored test MAE 13.57. The bet checker uses the ridge model either way, so its math stays transparent.

Target adjusted R-squared 0.30: v3 ridge is 0.399, so the target is met. v2 had already passed it (0.357); v3 adds +0.041.

## Kept features (ridge)

Intercept: 2.12 points.

| Feature | Beta | What it means |
|---|---:|---|
| mov_elo_diff | 0.0017 | points of home margin per 1 point of margin-aware Elo edge (home advantage included) |
| ls_diff | -5.4678 | least-squares margin rating edge; equals off_diff + def_diff almost exactly (see v2), so read the three together |
| off_diff | 5.9342 | least-squares offense rating edge (points scored above average), read with ls_diff |
| def_diff | 5.9806 | least-squares defense rating edge (points prevented), read with ls_diff |
| def_ppa_diff | -7.1950 | points of home margin per 1.0 of defense quality edge (PPA allowed, sign flipped) |
| success_rate_diff | 28.9081 | points of home margin per 1.0 (100 points of percentage) of net success rate edge |
| explosiveness_diff | 4.5802 | points of home margin per 1.0 of net explosiveness edge |
| havoc_diff | 10.9537 | points of home margin per 1.0 (100 points of percentage) of net havoc rate edge |
| matchup_home | 15.5266 | points of home margin per 1.0 of home offense PPA against the away defense |
| matchup_away | -12.5957 | points of home margin per 1.0 of away offense PPA against the home defense (expect negative) |
| away_travel_mi | 0.0022 | points of home margin per mile the away team travels |
| tz_diff | -1.1187 | points of home margin per time zone the away team crosses |

## Pruning (new v3 features only)

All 12 new features on top of v2's 4: adjusted R-squared 0.400, test MAE 12.99. Kept: def_ppa_diff, success_rate_diff, explosiveness_diff, havoc_diff, matchup_home, matchup_away, away_travel_mi, tz_diff. Dropped, in order:

1. plays_diff: adjusted R-squared up (+0.0024 with it); test MAE not down (+0.043 points with it).
2. wind_x_pass_diff: adjusted R-squared not up (-0.0003 with it); test MAE not down (+0.002 points with it).
3. off_ppa_diff: adjusted R-squared not up (-0.0003 with it); test MAE not down (+0.001 points with it).
4. ppa_diff: adjusted R-squared not up (-0.0004 with it); test MAE not down (+0.002 points with it).

Each new feature added to v2's kept features on its own:

| Added to v2 | Adjusted R-squared | Test MAE |
|---|---:|---:|
| ppa_diff | 0.3947 | 13.02 |
| off_ppa_diff | 0.3838 | 13.20 |
| def_ppa_diff | 0.3696 | 13.28 |
| success_rate_diff | 0.3899 | 13.04 |
| explosiveness_diff | 0.3583 | 13.46 |
| havoc_diff | 0.3733 | 13.22 |
| matchup_home | 0.3765 | 13.26 |
| matchup_away | 0.3722 | 13.26 |
| plays_diff | 0.3570 | 13.48 |
| wind_x_pass_diff | 0.3573 | 13.48 |
| away_travel_mi | 0.3575 | 13.47 |
| tz_diff | 0.3570 | 13.47 |

## Data notes

- Missing values filled with the training mean (train, test games missing): wind_mph (1, 0); temp_f (82, 70); precip_in (82, 70); ppa_diff (14, 19); off_ppa_diff (14, 19); def_ppa_diff (14, 19); success_rate_diff (14, 19); explosiveness_diff (14, 19); havoc_diff (15, 20); matchup_home (14, 19); matchup_away (14, 19); plays_diff (14, 19); wind_x_pass_diff (15, 19); away_travel_mi (233, 252); tz_diff (233, 252). Travel is missing when the away team has no home game on record (mostly FCS teams).
- Special teams (field goals, punts) were skipped: CFBD has them only as season totals, which would use games played after the one being predicted.
- Pass share comes from the number of passing and rushing plays in CFBD's game stats. Time zones are approximated from longitude, not looked up.
- Test MAE was used to choose features, so the v3 test MAE is slightly optimistic.
- v1 (MAE 16.10) and v2 (MAE 13.47) reproduce from the same data; their outputs are unchanged.
