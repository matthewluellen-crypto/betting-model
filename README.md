# betting-model

A college football margin model and a bet checker page called Matty Bets.

The model predicts the home team's margin of victory and turns it into win and cover chances. The current version (v3) is a ridge regression with team ratings, CFBD efficiency stats, matchup, travel, rest and weather features. An NFL model (v1) was added later on the same setup.

Matty Bets (`bet-checker.html`) is a single page that checks a bet slip against the model. It places no bets, contacts no sportsbook, and fetches nothing. It is a learning project.

![Matty Bets with a three-leg sample slip](docs/screenshots/bet-checker-slip.png)

## What to look at first

1. **`bet-checker.html`**: download it and open it in a browser. It works offline. Paste a leg like `Tennessee -4.5 -110` or tap one of the CFP game cards.
2. **`src/build_checker.py`**: builds `bet-checker.html`. It embeds the v3 ridge betas, every FBS team's current ratings and the upcoming schedule into the page.
3. **`outputs/backtest_v3.md`** and **`outputs/backtest_nfl.md`**: how the models did on games they were not trained on.
4. **`src/model_v2.py`**, **`src/backtest_v3.py`**: the feature and model code.

## Honest results

| | NFL v1 (ridge) | CFB v3 (ridge) |
|---|---:|---:|
| Adjusted R-squared (train) | 0.108 | 0.399 |
| Test MAE (points) | 10.05 | 12.94 |
| Residual SD (points) | 12.72 | 16.92 |
| Training games | 567 | 1830 |

The model misses single-game margins by about 17 points (one residual SD) in college. A "value" verdict on the page is not proof of an edge. Against the NFL closing line the model does not win: cover rate 48.5% against a 52.4% break-even. See the backtest files for detail.

![The Model tab, with model facts and the honesty note](docs/screenshots/bet-checker-model.png)

## Run it

Python 3 with pandas, numpy and scikit-learn. The NFL code reads parquet files, so it also needs pyarrow.

The downloaded data is not in this repo (about 250 MB of ESPN, CollegeFootballData, nflverse and Open-Meteo files). The code downloads it again on the first run and caches it in `data/`. The fitted models, feature tables, and backtest results are in `outputs/`, so you can read the results without downloading anything. Rebuilding the page needs the downloaded data, so run a backtest first.

```
python3 -m src.backtest         # v1: download (cached), build features, fit, backtest
python3 -m src.backtest_v2      # v2: margin-aware ratings
python3 -m src.backtest_v3      # v3: needs a free CollegeFootballData key
python3 -m src.backtest_nfl     # NFL v1
python3 -m src.build_checker    # rebuild bet-checker.html (after backtest_v3 and backtest_nfl)
```

v3 needs a free key from collegefootballdata.com in the `CFBD_API_KEY` environment variable or in `~/.cfbd_key`. The key is never stored in this repo.

## Steps and files

| Step | File | What it does |
|---|---|---|
| 1. Games | `src/load_cfb.py` | Downloads ESPN scoreboard JSON (FBS, by season and week, 2023 to 2026) into `data/raw/`, parses one row per game. Never reads the payload's odds field. |
| 1. Stadiums | `src/stadiums.py` | Looks up each venue's city and state (from ESPN) with the Open-Meteo geocoding API. Writes `data/stadiums.csv` with the source of each coordinate. Venues that do not resolve go to `data/stadiums_missing.csv` and get no weather. |
| 1. Weather | `src/weather.py` | Kickoff-hour wind, temperature and precipitation from Open-Meteo (archive API for past games, forecast API for recent games the archive lacks and for the demo games). Cached in `data/weather/`. |
| 2. Features | `src/features.py` | Elo (start 1500, K=20, +50 home, none at neutral sites, updated in kickoff order), wind_mph, rest_diff, qb_out, neutral_site. Writes `outputs/features.csv`. |
| 3. Model | `src/model.py` | Ridge regression (alpha 1.0) on margin, fit on 2023-2024. Writes `outputs/model.json` (betas, residual SD, R-squared). Probabilities assume normal residuals with the training residual SD. |
| 4. Backtest | `src/backtest.py` | Walk-forward test on 2025 and 2026 to date, betas fixed, Elo updated game by game. Writes `outputs/backtest.md` and `outputs/backtest_games.csv`. |
| 5. Demo | `src/predict.py` | Predictions for the four Dec 18-19, 2026 CFP first-round games, compared with `lines.csv`. Writes `outputs/predictions-dec-18-19.csv`. |

## Hand-filled inputs (project root, not in data/)

- `lines.csv`: market lines from your sportsbook (game, date, favorite, spread, moneyline).
  Leave unknown fields blank. `favorite` is the team the line is quoted for and must match
  the ESPN team name (for example `Miami`, `Texas`, `Tennessee`, `Indiana`). Spread is from
  that team's side, so `-4.5` means that team is laying 4.5.
- `qb_out.csv`: one row per team whose starting QB is out (game_id, team, qb_out=1,
  source = named news outlet). The feature is home QB out minus away QB out. In v1 no
  historical game is flagged, so the fitted qb_out beta is 0 and a flag changes nothing
  until historical QB data is added.

## v2 and v3 (built alongside v1; v1 outputs are unchanged)

```
python3 -m src.backtest_v2      # v2: margin-aware ratings (2021-2022 downloaded for warm-up only)
python3 -m src.predict_v2       # v2 Dec 18-19 predictions
python3 -m src.backtest_v3      # v3: CFBD efficiency, matchup and travel features, ridge vs gradient boosting
python3 -m src.build_checker    # rebuilds bet-checker.html from the v3 ridge model
```

- v2 writes `outputs/features_v2.csv`, `model_v2.json`, `backtest_v2.md`, `predictions-dec-18-19-v2.csv`.
- v3 needs a free CollegeFootballData key in `~/.cfbd_key` (or the `CFBD_API_KEY` variable); the raw data is
  cached in `data/cfbd/`, so later runs work without the network. It writes `outputs/features_v3.csv`,
  `model_v3.json`, `backtest_v3.md`, `predictions-dec-18-19-v3.csv`. Every v3 stat is a pre-game average over
  games before the game's week, so nothing uses a game's own result.
- `outputs/features.csv` carries the v1, v2 and v3 columns so the workbench can toggle them.
- Run order: `src.backtest` (or any backtest) rebuilds the feature table; run `src.backtest_v3` before
  `src.build_checker`.

## Matty Bets (bet-checker.html)

Matty Bets is the bet checker app. Open `bet-checker.html` by double-clicking it (phone or computer). It needs no server, no network and no files:
the v3 ridge betas, every FBS team's current ratings and the upcoming schedule are built into the page. Rebuild it
after new games with `python3 -m src.build_checker`. It places no bets.

A sticky bar at the top holds three tabs, Slip, Bet Log and Model (model facts and the honesty note), plus a
New Slip button that clears the slip in one tap and returns to the Slip tab (an Undo bar puts the legs back for 10
seconds; Clear Log works the same way), and a Refresh button that re-reads the saved slip and log and redraws them. A sport picker at the top left lists College
Football and NFL (live) and NBA and College Basketball (marked Soon, no model yet).

The page opens in a dark theme; the Light / Dark button at the top switches it, and the choice is remembered in this browser.

The page leads with **Your slip**. Add legs in any of three ways:

- **Paste slip**: copy the bet slip straight from the sportsbook app (theScore-style blocks: team, `Moneyline`
  or `Spread`, `Away @ Home`, odds; stake and footer lines such as `$`, `0.00` and `Stake All Singles` are skipped,
  and the Unicode minus sign is accepted), or type one leg per line, for example `Tennessee -4.5 -110` or
  `Miami ML -230`. Book spellings like `Miami FL` map to the model's team names. Each leg that cannot be read gets
  one short message saying what is missing; the rest are added. Every paste says what was already on the slip; turn on Replace Slip to clear it
  first. Legs already on the slip (same team, type, line, odds and opponent) are skipped and counted, from any add
  path. The leg list scrolls in its own box; big parlays show compact payouts ($12.5M, $86.7Q) and tiny chances as
  "<0.1%" or "effectively 0%", with a warning past 10 legs. Messier pastes (DraftKings style, odds in parentheses, Wager and To Win
  lines) fall back to matching each odds number with the nearest team name; when both teams of a game are near the
  odds, the closer team is used and the leg is marked CHECK ME.
- **Upload CSV**: columns `team, type, line, odds`, or the `lines.csv` layout (`game, date, favorite, spread,
  moneyline`). The file is read in the browser and never sent anywhere.
- **CFP game cards**: the four Dec 18-19 games with their verdicts already shown; one tap adds the leg.
- **Add one leg**: type a few letters of the team, then the line and odds. The opponent and venue come from the
  schedule; an opponent picker appears only when the team has no upcoming game listed.

Each leg shows the verdict (value, fair, bad value: 3 or more percentage points above or below the book's
break-even), the model probability, the book's implied probability, the edge in percentage points, and the
predicted margin with a plausible range of plus or minus one residual SD (about 17 points). Switch a leg between
spread and moneyline on the leg itself; "More" holds the venue (home, away, neutral), save to log and remove. The
header shows the whole parlay: model hit chance and the books' implied chance (legs multiplied as if independent,
which overstates the chance for legs in the same game) and the payout for $1 and $5. The slip and the bet log are
kept in this browser only. The bet log records game date, leg, probabilities, edge, verdict and a result you set;
Clear log needs a second tap to confirm.

## Definitions

- margin = home points minus away points. For neutral-site games, "home" is the team ESPN
  lists as home (the designated home team).
- elo_diff = home Elo minus away Elo, plus 50 unless neutral site.
- rest_diff = home days of rest minus away days of rest within the season; 0 when either
  team has no earlier game that season or is a non-FBS team (FCS schedules are not downloaded).
- wind_mph = 10 m wind at the kickoff hour, 0 for domes (ESPN `indoor` flag). Missing values
  are filled with the training mean.
- Cover probability = P(team margin > minus spread). Win probability = P(team margin > 0).
- market_implied_prob_with_vig converts the moneyline to a probability without removing the
  bookmaker margin, since only one side's price is known.

## NFL (v1, built alongside college; the college outputs are unchanged)

```
python3 -m src.backtest_nfl     # NFL: download (cached), features, ridge vs gradient boosting, backtests A-D, Week 14 demo
python3 -m src.build_checker    # rebuilds bet-checker.html with College Football and NFL
```

- Data: nflverse (free, open), the schedule file `games.csv` and play-by-play parquet files for 2021-2026, cached in
  `data/nfl/` and never re-downloaded. Stadium locations come from Open-Meteo geocoding (`data/nfl/stadiums.csv`),
  kickoff weather from Open-Meteo (`data/nfl/weather/`); dome and closed-roof games get wind 0. Code:
  `src/nfl_data.py`, `src/nfl_features.py`, `src/backtest_nfl.py`. The nfl_data_py package is not installed; the
  release files are read directly (the documented fallback). nflverse files the 2025 international games under the
  home team's US stadium and calls three open-air 2026 venues domes; the real venues and roofs are typed in by game
  (`GAME_VENUE_OVERRIDE`, `ROOF_OVERRIDE` in `src/nfl_data.py`).
- Elo home advantage: the log-loss fit is flat, anything from 35 to 60 Elo points is within 0.001 of the best (50).
  In points the home edge is about 2.5 (least squares) against about 7 in college.
- Seasons: 2021 is rating warm-up only, train 2022-2023 (567 games), test 2024, 2025 and 2026 to date (760 games).
  Super Bowls are excluded; London and other neutral-site games are flagged neutral.
- Features: margin-aware Elo (home advantage 50 Elo points and K 15, fitted on 2022-2023), least-squares ratings,
  pre-game EPA averages (offense, defense, success rate, explosiveness) blended with last season, rest_diff,
  weather and roof. Pruned with the college rule, it keeps rest_diff, mov_elo_diff, epa_diff and off_epa_diff.
- `nfl_qb_out.csv` has a header and no rows: there is no quarterback or injury data, so qb_out is all zeros.
- Outputs: `outputs/features_nfl.csv`, `model_nfl.json`, `backtest_nfl.md`, `predictions-nfl-week14.csv` and
  `nfl_lines.csv` (the Week 14 lines as nflverse publishes them, not a book's live prices).

| | NFL v1 (ridge) | CFB v3 (ridge) |
|---|---:|---:|
| Adjusted R-squared (train) | 0.108 | 0.399 |
| Test MAE (points) | 10.05 | 12.94 |
| Residual SD (points) | 12.72 | 16.92 |
| Training games | 567 | 1830 |

MAE is not comparable across sports (NFL margins are tighter); adjusted R-squared is the fairer comparison.
Ridge beat gradient boosting by 1.28 points of test MAE and is the primary model. Against the closing line it
does not win: cover rate 48.5% (break-even 52.4%), flat $1 on edges over 5 points returned -9.6%, and the book's
probabilities score better (Brier 0.208 against 0.220). See `outputs/backtest_nfl.md`.

In Matty Bets, NFL is live in the sport picker. Picking it makes paste, CSV and Add One Leg read NFL team names
(full names, nicknames, cities and codes such as KC). Each leg remembers its sport, so one slip can mix college and
NFL legs; legs saved before NFL existed are college. The Slip tab has an NFL Week 14 demo row below the college one.

## Links

- Portfolio: https://muse.ai/s/project-portfolio-xiv6exkarx01xme/EA0d5ILRkgqSwvImb7W4L73T0nu7UHMrp9V2rmJ7bw0
- There is no live demo. Download `bet-checker.html` and open it in a browser.
