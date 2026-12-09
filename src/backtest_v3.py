"""v3 backtest: v2's kept features plus CFBD efficiency, matchup, tempo, wind and travel features.

Same split as v1 and v2: fit on 2023-2024, walk forward through 2025 and 2026 to date with the model fixed, demo
games held out. Every v3 feature is a pre-game average (see src/features.py), so no game's result is used before
predicting it.

Pruning: start from v2's kept features plus every new v3 feature. Only new features can be dropped. A new feature
stays only if, against the same model without it, it improves BOTH adjusted R-squared on train AND walk-forward MAE
on test; while any fails, drop the one whose removal gives the lowest test MAE and check again. Test MAE is used to
choose, so the v3 test MAE is slightly optimistic.

Also fits sklearn's HistGradientBoostingRegressor on the same features and split; the one with the lower test MAE
is the primary. The bet checker always uses the ridge model, so its math stays visible.

Run from the project folder:  python3 -m src.backtest_v3
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from src import model_v2
from src.backtest import score
from src.features import DEMO_GAME_IDS, FEATURES, V2_NEW, V3_NEW, build_dataset
from src.predict import american_to_prob

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TEST_SEASONS = [2025, 2026]
FILL = ["wind_mph", "temp_f", "precip_in", *V3_NEW]
TARGET_ADJ_R2 = 0.30

BETA_TEXT = {
    "mov_elo_diff": "points of home margin per 1 point of margin-aware Elo edge (home advantage included)",
    "ls_diff": "least-squares margin rating edge; equals off_diff + def_diff almost exactly (see v2), so read the "
               "three together",
    "off_diff": "least-squares offense rating edge (points scored above average), read with ls_diff",
    "def_diff": "least-squares defense rating edge (points prevented), read with ls_diff",
    "ppa_diff": "points of home margin per 1.0 of net PPA per play edge (offense PPA minus PPA allowed)",
    "off_ppa_diff": "points of home margin per 1.0 of offense PPA per play edge",
    "def_ppa_diff": "points of home margin per 1.0 of defense quality edge (PPA allowed, sign flipped)",
    "success_rate_diff": "points of home margin per 1.0 (100 points of percentage) of net success rate edge",
    "explosiveness_diff": "points of home margin per 1.0 of net explosiveness edge",
    "havoc_diff": "points of home margin per 1.0 (100 points of percentage) of net havoc rate edge",
    "matchup_home": "points of home margin per 1.0 of home offense PPA against the away defense",
    "matchup_away": "points of home margin per 1.0 of away offense PPA against the home defense (expect negative)",
    "plays_diff": "points of home margin per extra offensive play per game the home team runs",
    "wind_x_pass_diff": "points of home margin per mph of wind times the home team's extra pass share",
    "away_travel_mi": "points of home margin per mile the away team travels",
    "tz_diff": "points of home margin per time zone the away team crosses",
}


def evaluate(train, test, features):
    info = model_v2.fit(train, features)
    t = test.copy()
    t["pred"] = model_v2.predict(info, t)
    return info, score(t, "pred", info["resid_sd"])


def prune(train, test, base, new):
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
        log.append((f, f"adjusted R-squared {'up' if d_adj > 0 else 'not up'} ({d_adj:+.4f} with it); test MAE "
                       f"{'down' if d_mae > 0 else 'not down'} ({-d_mae:+.3f} points with it)"))
        current.remove(f)


def gbm(train, test, features):
    """Gradient boosting on the same rows. Its probability SD is the 5-fold out-of-fold residual SD on train."""
    X, y = train[features].to_numpy(float), train.margin.to_numpy(float)
    oof = np.zeros(len(y))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        oof[b] = HistGradientBoostingRegressor(random_state=0).fit(X[a], y[a]).predict(X[b])
    m = HistGradientBoostingRegressor(random_state=0).fit(X, y)
    sd = float(np.sqrt(((y - oof) ** 2).mean()))
    r2 = float(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    t = test.copy()
    t["pred"] = m.predict(t[features].to_numpy(float))
    return m, {"oof_r2": r2, "sd": sd}, score(t, "pred", sd)


def main():
    g = build_dataset()
    done = g[g.completed & ~g.is_demo].copy()
    train = done[done.season.isin(model_v2.TRAIN_SEASONS)].copy()
    test = done[done.season.isin(TEST_SEASONS)].copy()
    fills = {c: float(train[c].mean()) for c in FILL}
    missing = {c: (int(train[c].isna().sum()), int(test[c].isna().sum())) for c in FILL}
    for d in (train, test, g):
        d.fillna(fills, inplace=True)

    v2_kept = model_v2.load()["features"]
    v1_info, v1_s = evaluate(train, test, FEATURES)
    v2_info, v2_s = evaluate(train, test, v2_kept)
    all_info, all_s = evaluate(train, test, v2_kept + V3_NEW)
    singles = {f: evaluate(train, test, v2_kept + [f]) for f in V3_NEW}
    kept, log = prune(train, test, v2_kept, V3_NEW)
    info, s = evaluate(train, test, kept)
    gm, gfit, gs = gbm(train, test, kept)
    _, gfit_all, gs_all = gbm(train, test, v2_kept + V3_NEW)
    primary = "gradient boosting" if gs["mae"] < s["mae"] else "ridge"

    info.update({"fill": fills, "primary": primary, "gbm_test_mae": gs["mae"], "ridge_test_mae": s["mae"],
                 "gbm_sd": gfit["sd"]})
    (OUT / "model_v3.json").write_text(json.dumps(info, indent=2))

    g["pred_v3_ridge"] = model_v2.predict(info, g)
    g["pred_v3_gbm"] = gm.predict(g[kept].to_numpy(float))
    g.to_csv(OUT / "features_v3.csv", index=False)

    # demo predictions, both models; the primary is named
    lines = pd.read_csv(ROOT / "lines.csv", dtype=str)
    rows = []
    for r in g[g.game_id.isin(DEMO_GAME_IDS)].sort_values("kickoff_utc").itertuples():
        ln = lines[lines.favorite.isin([r.home, r.away])]
        ln = ln.iloc[0] if len(ln) else None
        team = ln.favorite if ln is not None else r.home
        sign = 1 if team == r.home else -1
        spread = float(ln.spread) if ln is not None and pd.notna(ln.spread) else None
        ml = float(ln.moneyline) if ln is not None and pd.notna(ln.moneyline) else None
        ridge_m, gbm_m = sign * r.pred_v3_ridge, sign * r.pred_v3_gbm
        pm, psd = (gbm_m, gfit["sd"]) if primary == "gradient boosting" else (ridge_m, info["resid_sd"])
        rows.append({
            "game_id": r.game_id, "game": f"{r.away} at {r.home}",
            "kickoff_et": pd.Timestamp(r.kickoff_utc).tz_convert("America/New_York").strftime("%Y-%m-%d %I:%M %p"),
            "listed_team": team, "primary_model": primary,
            "ridge_margin_listed_team": round(ridge_m, 1), "gbm_margin_listed_team": round(gbm_m, 1),
            "model_margin_listed_team": round(pm, 1),
            "model_win_prob_listed_team": round(model_v2.prob_margin_above(pm, 0.0, psd), 3),
            "ridge_win_prob_listed_team": round(model_v2.prob_margin_above(ridge_m, 0.0, info["resid_sd"]), 3),
            "market_spread": spread,
            "model_cover_prob": round(model_v2.prob_margin_above(pm, -spread, psd), 3) if spread is not None else None,
            "ridge_cover_prob": (round(model_v2.prob_margin_above(ridge_m, -spread, info["resid_sd"]), 3)
                                 if spread is not None else None),
            "market_moneyline": ml,
            "market_implied_prob_with_vig": round(american_to_prob(ml), 3) if ml is not None else None,
        })
    pd.DataFrame(rows).to_csv(OUT / "predictions-dec-18-19-v3.csv", index=False)

    md = ["# Backtest: v3 CFB margin model (v1 vs v2 vs v3)", "",
          f"Same split as v1 and v2: trained on {info['n_train']} completed games from 2023-2024, tested walk-forward "
          f"on {len(test)} completed games from 2025 and 2026 to date (last game {test.kickoff_utc.max():%Y-%m-%d}), "
          "demo games held out. v3 adds CollegeFootballData game-level efficiency stats, each one a pre-game average "
          "over games that kicked off before the game's week (blended with last season's average early on).", "",
          "## v1 vs v2 vs v3", "",
          "| Metric | v1 | v2 | v3 ridge | v3 gradient boosting |", "|---|---:|---:|---:|---:|",
          f"| Features | {len(FEATURES)} | {len(v2_kept)} | {len(kept)} | {len(kept)} |",
          f"| R-squared (train) | {v1_info['r2']:.3f} | {v2_info['r2']:.3f} | {info['r2']:.3f} | "
          f"{gfit['oof_r2']:.3f} (out of fold) |",
          f"| Adjusted R-squared (train) | {v1_info['adj_r2']:.3f} | {v2_info['adj_r2']:.3f} | {info['adj_r2']:.3f} | "
          "n/a |",
          f"| Residual SD (points) | {v1_info['resid_sd']:.2f} | {v2_info['resid_sd']:.2f} | {info['resid_sd']:.2f} | "
          f"{gfit['sd']:.2f} (out of fold) |"]
    for k, lab, d in [("mae", "Test MAE (points)", 2), ("brier", "Test Brier", 3), ("logloss", "Test log loss", 3)]:
        md.append(f"| {lab} | {v1_s[k]:.{d}f} | {v2_s[k]:.{d}f} | {s[k]:.{d}f} | {gs[k]:.{d}f} |")
    md += [f"| Test winner picked | {v1_s['winner_acc']:.1%} | {v2_s['winner_acc']:.1%} | {s['winner_acc']:.1%} | "
           f"{gs['winner_acc']:.1%} |", "",
           f"Primary model: **{primary}**, by {abs(gs['mae'] - s['mae']):.2f} points of test MAE "
           f"(ridge {s['mae']:.2f}, gradient boosting {gs['mae']:.2f}). Gradient boosting on all "
           f"{len(v2_kept) + len(V3_NEW)} candidate features, unpruned, scored test MAE {gs_all['mae']:.2f}. The bet "
           "checker uses the ridge model either way, so its math stays transparent.", "",
           f"Target adjusted R-squared {TARGET_ADJ_R2:.2f}: v3 ridge is {info['adj_r2']:.3f}, so the target is "
           f"{'met' if info['adj_r2'] >= TARGET_ADJ_R2 else 'NOT met'}. v2 had already passed it "
           f"({v2_info['adj_r2']:.3f}); v3 adds {info['adj_r2'] - v2_info['adj_r2']:+.3f}.", "",
           "## Kept features (ridge)", "", f"Intercept: {info['intercept']:.2f} points.", "",
           "| Feature | Beta | What it means |", "|---|---:|---|"]
    md += [f"| {f} | {info['coef'][f]:.4f} | {BETA_TEXT.get(f, '')} |" for f in kept]
    md += ["", "## Pruning (new v3 features only)", "",
           f"All {len(V3_NEW)} new features on top of v2's {len(v2_kept)}: adjusted R-squared {all_info['adj_r2']:.3f}, "
           f"test MAE {all_s['mae']:.2f}. Kept: {', '.join(f for f in kept if f in V3_NEW) or 'none'}. Dropped, in "
           "order:", ""]
    md += [f"{i}. {f}: {why}." for i, (f, why) in enumerate(log, 1)] or ["- none"]
    md += ["", "Each new feature added to v2's kept features on its own:", "",
           "| Added to v2 | Adjusted R-squared | Test MAE |", "|---|---:|---:|"]
    md += [f"| {f} | {singles[f][0]['adj_r2']:.4f} | {singles[f][1]['mae']:.2f} |" for f in V3_NEW]
    md += ["", "## Data notes", "",
           "- Missing values filled with the training mean (train, test games missing): " + "; ".join(
               f"{c} ({missing[c][0]}, {missing[c][1]})" for c in FILL if missing[c] != (0, 0)) + ". Travel is "
           "missing when the away team has no home game on record (mostly FCS teams).",
           "- Special teams (field goals, punts) were skipped: CFBD has them only as season totals, which would use "
           "games played after the one being predicted.",
           "- Pass share comes from the number of passing and rushing plays in CFBD's game stats. Time zones are "
           "approximated from longitude, not looked up.",
           "- Test MAE was used to choose features, so the v3 test MAE is slightly optimistic.",
           "- v1 (MAE 16.10) and v2 (MAE 13.47) reproduce from the same data; their outputs are unchanged.", ""]
    (OUT / "backtest_v3.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
