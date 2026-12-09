"""v2 demo predictions for the Dec 18-19, 2026 CFP first-round games (v1's src/predict.py is unchanged).

Uses outputs/model_v2.json and outputs/features_v2.csv, which src.backtest_v2 writes. Compares with the
hand-filled lines.csv. Numbers only: it does not recommend bets, and it fetches no odds.

Run after the v2 backtest:  python3 -m src.predict_v2
"""
from pathlib import Path

import pandas as pd

from src import model_v2
from src.features import DEMO_GAME_IDS
from src.predict import american_to_prob

ROOT = Path(__file__).resolve().parent.parent


def main():
    info = model_v2.load()
    sd = info["resid_sd"]
    g = pd.read_csv(ROOT / "outputs" / "features_v2.csv", dtype={"game_id": str, "venue_id": str})
    g["kickoff_utc"] = pd.to_datetime(g.kickoff_utc, utc=True)
    demo = g[g.game_id.isin(DEMO_GAME_IDS)].copy()
    demo["model_home_margin"] = model_v2.predict(info, demo)
    lines = pd.read_csv(ROOT / "lines.csv", dtype=str)

    out = []
    for r in demo.sort_values("kickoff_utc").itertuples():
        ln = lines[lines.favorite.isin([r.home, r.away])]
        ln = ln.iloc[0] if len(ln) else None
        team = ln.favorite if ln is not None else r.home
        sign = 1 if team == r.home else -1
        team_margin = sign * r.model_home_margin
        spread = float(ln.spread) if ln is not None and pd.notna(ln.spread) else None
        ml = float(ln.moneyline) if ln is not None and pd.notna(ln.moneyline) else None
        notes = ["ratings from games before Dec 18, 2026 only"]
        if spread is None:
            notes.append("no spread in lines.csv, cover prob not computed")
        row = {
            "game_id": r.game_id,
            "game": f"{r.away} at {r.home}",
            "kickoff_et": r.kickoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d %I:%M %p"),
            "venue": r.venue,
            "listed_team": team,
        }
        row.update({f: round(float(getattr(r, f)), 2) for f in info["features"]})
        row.update({
            "model_home_margin": round(r.model_home_margin, 1),
            "model_margin_listed_team": round(team_margin, 1),
            "market_spread": spread,
            "model_cover_prob": (round(model_v2.prob_margin_above(team_margin, -spread, sd), 3)
                                 if spread is not None else None),
            "model_win_prob_listed_team": round(model_v2.prob_margin_above(team_margin, 0.0, sd), 3),
            "market_moneyline": ml,
            "market_implied_prob_with_vig": round(american_to_prob(ml), 3) if ml is not None else None,
            "notes": "; ".join(notes),
        })
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "outputs" / "predictions-dec-18-19-v2.csv", index=False)
    print(df.drop(columns=["notes", "venue"]).to_string(index=False))


if __name__ == "__main__":
    main()
