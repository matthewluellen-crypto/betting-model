"""v2 backtest: v1's five features plus margin-aware ratings and weather candidates, then pruning.

Same split as v1 so the numbers compare directly: fit on 2023-2024, walk forward through 2025 and 2026 to date
with betas fixed. Every rating feature uses only games that kicked off before the game it describes (Elo game by
game; least-squares ratings before each week). 2021-2022 games only warm the ratings up. The Dec 18-19, 2026 CFP
games are held out. v1 outputs are not touched; v2 writes outputs/features_v2.csv, model_v2.json and
backtest_v2.md.

Pruning (as the v2 spec asks): start from all candidate features. A feature stays only if, compared with the same
model without it, it improves BOTH adjusted R-squared on train AND walk-forward MAE on test. While any feature
fails that test, drop the one whose removal gives the lowest test MAE, then check again. Because test MAE is used
to choose features, the v2 test MAE is slightly optimistic; the report says so.

Run from the project folder:  python3 -m src.backtest_v2   (after or instead of python3 -m src.backtest)
"""
import sys
from pathlib import Path

import pandas as pd

from src import model_v2
from src.backtest import score
from src.features import FEATURES, V2_NEW, V3_NEW, V3_TEAM_COLS, build_dataset

ROOT = Path(__file__).resolve().parent.parent
TEST_SEASONS = [2025, 2026]
CANDIDATES = FEATURES + V2_NEW
FILL = ["wind_mph", "temp_f", "precip_in"]          # filled with the training mean when missing

BETA_TEXT = {
    "elo_diff": "points of home margin per 1 point of win/loss Elo edge (v1 Elo, home advantage included)",
    "wind_mph": "points of home margin per 1 mph of kickoff wind",
    "rest_diff": "points of home margin per extra day of rest the home team has over the away team",
    "qb_out": "points of home margin when the home QB is out (+1) or the away QB is out (-1)",
    "neutral_site": "points of home margin added at a neutral site, on top of the ratings",
    "mov_elo_diff": "points of home margin per 1 point of margin-aware Elo edge (home advantage included)",
    "ls_diff": "points of home margin per 1 point of least-squares rating edge; 1.0 would mean the rating gap is "
               "taken at face value",
    "off_diff": "points of home margin per 1 point by which the home offense rates above the away offense",
    "def_diff": "points of home margin per 1 point by which the home defense rates above the away defense "
                "(points prevented)",
    "temp_f": "points of home margin per 1 degree F of kickoff temperature",
    "precip_in": "points of home margin per 1 inch of kickoff-hour precipitation",
    "indoor": "points of home margin when the stadium is indoors (1) rather than open (0)",
}


def evaluate(train, test, features):
    info = model_v2.fit(train, features)
    t = test.copy()
    t["pred"] = model_v2.predict(info, t)
    return info, score(t, "pred", info["resid_sd"]), t


def prune(train, test, features):
    """Backward elimination; returns (kept features, log of (dropped, reason) pairs)."""
    current, log = list(features), []
    while len(current) > 1:
        info, s, _ = evaluate(train, test, current)
        fails = []
        for f in current:
            rest = [x for x in current if x != f]
            i2, s2, _ = evaluate(train, test, rest)
            d_adj, d_mae = info["adj_r2"] - i2["adj_r2"], s2["mae"] - s["mae"]
            if not (d_adj > 0 and d_mae > 0):
                fails.append((s2["mae"], -i2["adj_r2"], f, d_adj, d_mae))
        if not fails:
            break
        _, _, f, d_adj, d_mae = min(fails)
        why = []
        why.append(f"adjusted R-squared {'up' if d_adj > 0 else 'not up'} ({d_adj:+.4f} with it)")
        why.append(f"test MAE {'down' if d_mae > 0 else 'not down'} ({-d_mae:+.3f} points with it)")
        log.append((f, "; ".join(why)))
        current.remove(f)
    return current, log


def main():
    g = build_dataset(refresh="--refresh" in sys.argv)
    done = g[g.completed & ~g.is_demo].copy()
    train = done[done.season.isin(model_v2.TRAIN_SEASONS)].copy()
    test = done[done.season.isin(TEST_SEASONS)].copy()
    fills = {c: float(train[c].mean()) for c in FILL}
    missing = {c: (int(train[c].isna().sum()), int(test[c].isna().sum())) for c in FILL}
    for d in (train, test, g):
        d.fillna(fills, inplace=True)

    v1_info, v1_s, _ = evaluate(train, test, FEATURES)
    all_info, all_s, _ = evaluate(train, test, CANDIDATES)
    singles = {f: evaluate(train, test, FEATURES + [f]) for f in V2_NEW}
    kept, log = prune(train, test, CANDIDATES)
    info, s, t = evaluate(train, test, kept)
    info["fill"] = fills
    model_v2.save(info)

    g["pred_v2"] = model_v2.predict(info, g)
    v3_cols = [c for c in g.columns if c in V3_NEW or c in V3_TEAM_COLS]
    g.drop(columns=v3_cols).to_csv(ROOT / "outputs" / "features_v2.csv", index=False)

    def by_season(inf, feats):
        out = {}
        for label, sub in [("2025", test[test.season == 2025]), ("2026 to date", test[test.season == 2026])]:
            x = sub.copy()
            x["pred"] = model_v2.predict(inf, x)
            out[label] = score(x, "pred", inf["resid_sd"])
        return out

    v1_by, v2_by = by_season(v1_info, FEATURES), by_season(info, kept)
    dropped = [f for f, _ in log]
    md = ["# Backtest: v2 CFB margin model (v1 vs v2)", "",
          f"Same split as v1: trained on {info['n_train']} completed games from 2023-2024 (Ridge, alpha "
          f"{info['alpha']}), tested walk-forward on {len(test)} completed games from 2025 and 2026 to date "
          f"(last game {test.kickoff_utc.max():%Y-%m-%d}), betas fixed after training. 2021-2022 games were "
          "downloaded only to warm the ratings up; they are never trained or tested on. Every rating uses only "
          "games that kicked off before the game it describes. The four Dec 18-19, 2026 CFP games are held out.", "",
          "## v1 vs v2", "",
          "| Metric | v1 (5 features) | v2 (kept features) |", "|---|---:|---:|",
          f"| Features | {len(FEATURES)} | {len(kept)} |",
          f"| R-squared (train) | {v1_info['r2']:.3f} | {info['r2']:.3f} |",
          f"| Adjusted R-squared (train) | {v1_info['adj_r2']:.3f} | {info['adj_r2']:.3f} |",
          f"| Residual SD (train, points) | {v1_info['resid_sd']:.2f} | {info['resid_sd']:.2f} |",
          f"| Test MAE (points) | {v1_s['mae']:.2f} | {s['mae']:.2f} |",
          f"| Test Brier | {v1_s['brier']:.3f} | {s['brier']:.3f} |",
          f"| Test log loss | {v1_s['logloss']:.3f} | {s['logloss']:.3f} |",
          f"| Test winner picked | {v1_s['winner_acc']:.1%} | {s['winner_acc']:.1%} |", "",
          "| Test set | Games | v1 MAE | v2 MAE | v1 winner | v2 winner |", "|---|---:|---:|---:|---:|---:|"]
    md += [f"| {k} | {v2_by[k]['games']} | {v1_by[k]['mae']:.2f} | {v2_by[k]['mae']:.2f} | "
           f"{v1_by[k]['winner_acc']:.1%} | {v2_by[k]['winner_acc']:.1%} |" for k in v2_by]
    md += ["", "Brier, log loss and winner picked score the straight-up win probability P(margin > 0), as in v1. "
           "Cover probability is still not scored: there are no historical spreads, and nothing fetches odds.", "",
           "## Kept features", "", f"Intercept: {info['intercept']:.2f} points.", "",
           "| Feature | Beta | What it means |", "|---|---:|---|"]
    text = dict(BETA_TEXT)
    trio = {"ls_diff", "off_diff", "def_diff"} <= set(kept)
    if trio:
        gap = train.off_diff + train.def_diff - train.ls_diff
        corr = float(train.ls_diff.corr(train.off_diff + train.def_diff))
        c = info["coef"]
        eff_off, eff_def = c["off_diff"] + c["ls_diff"], c["def_diff"] + c["ls_diff"]
        alt_info, alt_s, _ = evaluate(train, test, [f for f in kept if f != "ls_diff"])
        text["ls_diff"] = ("not readable on its own: ls_diff is off_diff + def_diff to within a few hundredths of a "
                           "point, so its large negative beta cancels most of the two positive ones (see the note)")
        text["off_diff"] = (f"read together with ls_diff: net {eff_off:.2f} points of home margin per 1 point of "
                            "offense edge")
        text["def_diff"] = (f"read together with ls_diff: net {eff_def:.2f} points of home margin per 1 point of "
                            "defense edge")
    md += [f"| {f} | {info['coef'][f]:.4f} | {text[f]} |" for f in kept]
    if trio:
        md += ["", f"Note: on the training games, ls_diff and off_diff + def_diff correlate at {corr:.4f}, and they "
               f"differ by a standard deviation of only {gap.std():.3f} points (the margin fit and the offense/defense "
               "fit are separate least-squares solves on the same games, and they give almost the same answer). The three betas are "
               "therefore one rating counted twice, and their large opposite values cancel. Without ls_diff the "
               f"model is practically the same: adjusted R-squared {alt_info['adj_r2']:.3f}, test MAE "
               f"{alt_s['mae']:.2f} (vs {info['adj_r2']:.3f} and {s['mae']:.2f} with it). ls_diff stays only "
               "because the pruning rule keeps any feature that improves both numbers, however little; that small "
               "gain comes from a 0.01-point difference and is likely noise."]
    md += ["", "## Pruning", "",
           f"Started from all {len(CANDIDATES)} candidates (v1's five plus {', '.join(V2_NEW)}). All {len(CANDIDATES)} "
           f"together: adjusted R-squared {all_info['adj_r2']:.3f}, test MAE {all_s['mae']:.2f}. A feature was "
           "kept only if, against the same model without it, it raised adjusted R-squared on train AND lowered "
           "walk-forward MAE on test. Dropped, in order:", ""]
    md += [f"{i}. {f}: {why}." for i, (f, why) in enumerate(log, 1)] or ["- none"]
    md += ["", "Each new feature added to v1's five on its own (for scale):", "",
           "| Added to v1 | Adjusted R-squared | Test MAE |", "|---|---:|---:|"]
    md += [f"| {f} | {singles[f][0]['adj_r2']:.3f} | {singles[f][1]['mae']:.2f} |" for f in V2_NEW]
    md += ["", "## Data notes", "",
           "- Missing values filled with the training mean: " + "; ".join(
               f"{c} {fills[c]:.2f} ({missing[c][0]} train, {missing[c][1]} test games)" for c in FILL) + ".",
           "- Least-squares ratings use every completed game since 2021 with equal weight (as specified), "
           "recomputed before each ESPN week from games that kicked off before that week's first game. Teams "
           "with no earlier game get 0. off_diff and def_diff together carry nearly the same information as "
           "ls_diff.",
           "- Test MAE was used to choose the kept features, so the v2 test MAE is slightly optimistic: the test "
           "seasons are no longer fully untouched. A clean check needs a season the selection never saw.",
           "- qb_out is still 0 for every historical game.", "",
           "## What moved R-squared and what did not", "", "SUMMARY", ""]
    best = max(V2_NEW, key=lambda f: singles[f][0]["adj_r2"])
    weather = [f for f in ("temp_f", "precip_in", "indoor")]
    summary = (
        f"What moved it: margin-aware ratings, above all the least-squares rating {best}, which on its own lifts "
        f"adjusted R-squared from {v1_info['adj_r2']:.3f} to {singles[best][0]['adj_r2']:.3f} and cuts test MAE "
        f"from {v1_s['mae']:.2f} to {singles[best][1]['mae']:.2f} points, because v1's Elo only knew who won, not "
        f"by how much. What barely moved it: margin-of-victory Elo helps but much less "
        f"({singles['mov_elo_diff'][0]['adj_r2']:.3f} on its own), and the weather columns "
        f"({', '.join(weather)}) add little or nothing once the ratings are in. What it still is: a residual SD of "
        f"{info['resid_sd']:.1f} points, so a single game's margin stays very uncertain, and with no historical "
        "spreads nothing here shows an edge over the betting line."
    )
    md = [summary if x == "SUMMARY" else x for x in md]
    (ROOT / "outputs" / "backtest_v2.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
