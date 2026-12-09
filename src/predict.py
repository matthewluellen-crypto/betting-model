"""Demo predictions for the Dec 18-19, 2026 CFP first-round games.

Reads lines.csv (filled by hand) and compares the model to it. It lists numbers
only; it does not recommend bets.

Run after the backtest:  python3 -m src.predict
"""
from pathlib import Path

import pandas as pd

from src import model
from src.features import DEMO_GAME_IDS

ROOT = Path(__file__).resolve().parent.parent


def american_to_prob(ml):
    ml = float(ml)
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def main():
    info = model.load()
    sd = info["resid_sd"]
    g = pd.read_csv(ROOT / "outputs" / "features.csv", dtype={"game_id": str, "venue_id": str})
    g["kickoff_utc"] = pd.to_datetime(g.kickoff_utc, utc=True)
    demo = g[g.game_id.isin(DEMO_GAME_IDS)].copy()
    demo["wind_note"] = demo.weather_source.fillna("missing").map(
        {"forecast": "Open-Meteo forecast, will change before kickoff", "dome": "dome",
         "archive": "archive", "missing": f"missing, filled with training mean {info['wind_fill']:.1f}"})
    demo["wind_mph"] = demo.wind_mph.fillna(info["wind_fill"])
    demo["model_home_margin"] = model.predict(info, demo)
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
        notes = [f"wind: {r.wind_note}"]
        if r.qb_out == 0:
            notes.append("qb_out=0 (not checked; beta is 0 in v1)")
        if spread is None:
            notes.append("no spread in lines.csv, cover prob not computed")
        out.append({
            "game_id": r.game_id,
            "game": f"{r.away} at {r.home}",
            "kickoff_et": r.kickoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d %I:%M %p"),
            "venue": r.venue,
            "listed_team": team,
            "elo_diff": round(r.elo_diff, 1),
            "wind_mph": round(r.wind_mph, 1),
            "rest_diff": r.rest_diff,
            "qb_out": r.qb_out,
            "neutral_site": r.neutral_site,
            "model_home_margin": round(r.model_home_margin, 1),
            "model_margin_listed_team": round(team_margin, 1),
            "market_spread": spread,
            "model_cover_prob": round(model.prob_margin_above(team_margin, -spread, sd), 3) if spread is not None else None,
            "model_win_prob_listed_team": round(model.prob_margin_above(team_margin, 0.0, sd), 3),
            "market_moneyline": ml,
            "market_implied_prob_with_vig": round(american_to_prob(ml), 3) if ml is not None else None,
            "notes": "; ".join(notes),
        })
    df = pd.DataFrame(out)
    df.to_csv(ROOT / "outputs" / "predictions-dec-18-19.csv", index=False)
    print(df.drop(columns=["notes", "venue"]).to_string(index=False))


if __name__ == "__main__":
    main()
