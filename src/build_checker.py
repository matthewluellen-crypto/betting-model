"""Build bet-checker.html: one standalone page (no server, no network, no files) from the v3 ridge model.

The page embeds the ridge betas, residual SD and fill values from outputs/model_v3.json, plus a team table: each
FBS team's current ratings and efficiency stats, i.e. what a game played after every completed game would see.
The table comes from the same code as the backtest: one placeholder game per team is added in a week after the
last completed game, and add_mov_elo / add_ls_ratings / add_v3_stats fill in its pre-game values. Nothing in the
placeholder week is ever completed, so it never changes a rating.

Revision 1 (checker UX prompt): the page leads with "Your slip". Legs come from pasted sportsbook text, an
uploaded CSV (read in the browser only), one-tap demo cards, or a single searchable team picker; the opponent and
venue come from the embedded schedule of upcoming games. The model, betas and team table are unchanged.

Revision 2 (checker design prompt): dark theme by default with a Light / Dark toggle (remembered in localStorage),
bigger numbers, probability bars, team abbreviations, legs stacked in one slip card. Visual only.

Paste fix: the paste box reads real multi-line sportsbook slips (team / type / "Away @ Home" / odds blocks,
stake and footer lines skipped, Unicode minus accepted) as well as one leg per line, with one error per failed leg.

Revision 3 (Matty Bets prompt): renamed Matty Bets (file name and localStorage keys unchanged), local display
and body fonts, a sticky app bar with Slip / Bet Log / Model views and a New Slip button, odds in parentheses and a
tolerant fallback parser for messy pastes that flags guessed picks CHECK ME, and a sport picker built from a SPORTS
list (College Football live; NFL, NBA and College Basketball marked Soon, with no model and no invented numbers).

Paste fix 2: in bowl slips the first "@" line in a block is the matchup and later ones ("Texas Bowl @ Houston, TX")
are the venue, which makes the leg neutral site; a matchup team the model does not rate is reported as that.

Paste fix 3: a Replace Slip toggle on the paste card (off by default), a note on every paste saying what was
already on the slip, "More Info" lines dropped, and a blank line only ends a leg block that already has odds.

Parlay fix: duplicate legs are skipped (and counted) on every add path, big payouts read $12.5M / $4.2B / $86.7Q,
tiny combined chances read <0.1% or effectively 0%, over 10 legs gets a plain warning, and the leg list scrolls
inside its own box (max 60% of the screen height).

Problem 4 of the parlay fix: New Slip and Clear Log clear on one tap with a 10 second Undo; a Refresh button in
the header re-reads the saved slip and log and redraws everything.

Font fix: the condensed display face is kept only for the brand, payouts, big percentages and team abbreviations;
words (leg names, chips, buttons, tabs, headings, labels, demo text) use normal-width Helvetica Neue.

NFL (nfl complete prompt): when outputs/model_nfl.json exists, the page embeds the NFL ridge model, the 32 teams'
current values, the rest of the 2026 schedule and the Week 14 demo row, and enables NFL in the sport picker. Each
leg carries its sport; legs saved before this change are college football.

Run after the v3 backtest:  python3 -m src.build_checker
"""
import json
from pathlib import Path

import pandas as pd

from src.features import (DEMO_GAME_IDS, SEASONS, WARMUP_SEASONS, add_ls_ratings, add_mov_elo, add_v3_stats,
                          load_cfb)

ROOT = Path(__file__).resolve().parent.parent
TEAM_FIELDS = ["elo", "ls", "off", "def", "off_ppa", "def_ppa", "off_sr", "def_sr", "off_expl", "def_expl",
               "off_havoc", "def_havoc"]
JS_FEATURES = {"mov_elo_diff", "ls_diff", "off_diff", "def_diff", "ppa_diff", "off_ppa_diff", "def_ppa_diff",
               "success_rate_diff", "explosiveness_diff", "havoc_diff", "matchup_home", "matchup_away",
               "away_travel_mi", "tz_diff", "neutral_site"}


def team_table():
    h = load_cfb(download_first=False, seasons=WARMUP_SEASONS + SEASONS)
    cur = h.season.max()
    counts = pd.concat([h[h.season == cur].home_id, h[h.season == cur].away_id]).value_counts()
    names = {**dict(zip(h.away_id, h.away)), **dict(zip(h.home_id, h.home))}
    fbs = sorted(t for t in counts[counts >= 6].index if names.get(t) not in (None, "TBD"))   # TBD: unnamed bowl slots
    after = h.kickoff_utc.max() + pd.Timedelta(days=30)
    fake = pd.DataFrame({
        "game_id": [f"state-{t}" for t in fbs], "season": cur, "season_type": 9, "week": 99,
        "kickoff_utc": after, "completed": False, "neutral_site": 1, "home_id": fbs, "away_id": "state-none",
        "home": [names[t] for t in fbs], "away": "none", "margin": float("nan"),
        "home_pts": float("nan"), "away_pts": float("nan"), "venue_id": None})
    x = pd.concat([h, fake], ignore_index=True).sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)
    x = add_v3_stats(add_ls_ratings(add_mov_elo(x)))
    st = x[x.game_id.str.startswith("state-")]
    cols = {"elo": "home_mov_elo", "ls": "home_ls", "off": "home_off", "def": "home_def"}
    cols.update({c: f"home_{c}" for c in TEAM_FIELDS if c not in cols})
    stadiums = pd.read_csv(ROOT / "data" / "stadiums.csv", dtype={"venue_id": str}).set_index("venue_id")
    usual = h[(h.neutral_site == 0) & h.venue_id.notna()].groupby("home_id").venue_id.agg(
        lambda v: v.astype(str).mode().iloc[0])
    teams = {}
    for r in st.itertuples():
        tid = r.home_id
        rec = {k: (None if pd.isna(getattr(r, v)) else round(float(getattr(r, v)), 6)) for k, v in cols.items()}
        vid = usual.get(tid)
        if vid is not None and vid in stadiums.index:
            rec["lat"], rec["lon"] = float(stadiums.loc[vid, "lat"]), float(stadiums.loc[vid, "lon"])
            rec["stadium"] = str(stadiums.loc[vid, "venue"])
        teams[names[tid]] = rec
    return dict(sorted(teams.items())), str(h[h.completed].kickoff_utc.max())


def demo_games():
    f = pd.read_csv(ROOT / "outputs" / "predictions-dec-18-19-v3.csv", dtype=str)
    lines = pd.read_csv(ROOT / "lines.csv", dtype=str)
    out = []
    for r in f.itertuples():
        away, home = r.game.split(" at ")
        ln = lines[lines.favorite == r.listed_team].iloc[0]
        spread = None if pd.isna(ln.spread) else float(ln.spread)
        ml = None if pd.isna(ln.moneyline) else float(ln.moneyline)
        out.append({"label": f"{r.game} ({ln.date})", "home": home, "away": away, "neutral": False,
                    "team": "home" if r.listed_team == home else "away",
                    "type": "spread" if spread is not None else "moneyline",
                    "line": spread if spread is not None else 0, "odds": -110 if spread is not None else ml,
                    "file_margin": float(r.ridge_margin_listed_team),
                    "file_cover": None if pd.isna(r.ridge_cover_prob) else float(r.ridge_cover_prob),
                    "file_win": float(r.ridge_win_prob_listed_team)})
    return out


def upcoming_games(teams):
    """Scheduled games after the last completed one, both teams in the team table: the checker uses them to fill
    in a leg's opponent and venue. Dates are US Eastern."""
    h = load_cfb(download_first=False, seasons=SEASONS)
    last = h[h.completed].kickoff_utc.max()
    up = h[~h.completed & (h.kickoff_utc > last)].sort_values("kickoff_utc")
    return [{"home": r.home, "away": r.away, "neutral": bool(r.neutral_site),
             "date": r.kickoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d"),
             "name": r.notes if isinstance(r.notes, str) and r.notes else ""}
            for r in up.itertuples() if r.home in teams and r.away in teams]


NFL_JS_FEATURES = {"mov_elo_diff", "ls_diff", "off_diff", "def_diff", "epa_diff", "off_epa_diff", "def_epa_diff",
                   "success_rate_diff", "explosiveness_diff", "matchup_home", "matchup_away", "rest_diff",
                   "neutral_site", "indoor", "wind_mph", "temp_f", "precip_in"}
NFL_NICK_AMBIGUOUS = {"Los Angeles", "New York"}


def nfl_block():
    """NFL model, team table, upcoming games and the demo week, from outputs/model_nfl.json and friends. None when
    the NFL model has not been built, in which case NFL stays disabled in the page."""
    path = ROOT / "outputs" / "model_nfl.json"
    if not path.exists():
        return None
    info = json.loads(path.read_text())
    missing = [f for f in info["features"] if f not in NFL_JS_FEATURES]
    if missing:
        raise SystemExit(f"bet-checker has no NFL formula for: {missing}")
    code_name = {c: t["name"] for c, t in info["teams"].items()}
    teams = {t["name"]: {**{k: v for k, v in t.items() if k != "name"}, "code": c} for c, t in info["teams"].items()}
    aliases = {}
    for c, full in code_name.items():
        nick = full.split(" ")[-1]
        city = full[: -len(nick) - 1]
        aliases[c.lower()] = full
        aliases[nick.lower()] = full
        if city not in NFL_NICK_AMBIGUOUS:
            aliases[city.lower()] = full
    aliases.update({"la rams": "Los Angeles Rams", "la chargers": "Los Angeles Chargers", "ny giants": "New York Giants",
                    "ny jets": "New York Jets", "niners": "San Francisco 49ers", "bucs": "Tampa Bay Buccaneers",
                    "pats": "New England Patriots", "washington": "Washington Commanders", "lar": "Los Angeles Rams",
                    "jac": "Jacksonville Jaguars", "wsh": "Washington Commanders", "kan": "Kansas City Chiefs"})
    f = pd.read_csv(ROOT / "outputs" / "features_nfl.csv")
    f["kickoff_utc"] = pd.to_datetime(f.kickoff_utc, utc=True)
    last = pd.Timestamp(info["last_game"])
    up = f[(~f.completed.astype(bool)) & (f.kickoff_utc > last)].sort_values("kickoff_utc")
    games = [{"home": code_name[r.home], "away": code_name[r.away], "neutral": bool(r.neutral_site),
              "date": r.kickoff_utc.tz_convert("America/New_York").strftime("%Y-%m-%d"), "name": f"NFL Week {int(r.week)}",
              "rest_diff": None if pd.isna(r.rest_diff) else float(r.rest_diff), "indoor": int(r.indoor)}
             for r in up.itertuples()]
    demo = []
    pred = pd.read_csv(ROOT / "outputs" / "predictions-nfl-week14.csv")
    for r in pred.itertuples():
        if pd.isna(r.spread_favorite):
            continue
        fav_home = r.favorite == r.home
        demo.append({"label": f"{r.game} ({r.date})", "home": code_name[r.home], "away": code_name[r.away],
                     "neutral": bool(r.neutral_site), "team": "home" if fav_home else "away", "type": "spread",
                     "line": float(r.spread_favorite), "odds": -110, "file_margin": float(r.ridge_margin_favorite),
                     "file_cover": float(r.ridge_cover_prob_favorite), "file_win": float(r.ridge_win_prob_favorite)})
    model = {"intercept": info["intercept"], "coef": info["coef"], "sd": info["resid_sd"], "fill": info["fill"],
             "hfa": info["elo_hfa"], "adj_r2": info["adj_r2"], "test_mae": info["ridge_test_mae"],
             "hgb_test_mae": info["hgb_test_mae"], "primary": info["primary"],
             "last_game": pd.Timestamp(info["last_game"]).tz_convert("America/New_York").strftime("%Y-%m-%d"),
             "n_train": info["n_train"]}
    return {"model": model, "teams": teams, "aliases": aliases, "games": games, "demo": demo}


def main():
    info = json.loads((ROOT / "outputs" / "model_v3.json").read_text())
    missing = [f for f in info["features"] if f not in JS_FEATURES]
    if missing:
        raise SystemExit(f"bet-checker has no formula for: {missing}")
    teams, last = team_table()
    model = {"intercept": info["intercept"], "coef": info["coef"], "sd": info["resid_sd"],
             "fill": {k: v for k, v in info["fill"].items() if k in info["features"]},
             "adj_r2": info["adj_r2"], "test_mae": info["ridge_test_mae"], "last_game": last}
    html = TEMPLATE.replace("/*MODEL*/null", json.dumps(model)).replace("/*TEAMS*/null", json.dumps(teams)) \
                   .replace("/*DEMO*/null", json.dumps(demo_games())) \
                   .replace("/*GAMES*/null", json.dumps(upcoming_games(teams))) \
                   .replace("/*NFL*/null", json.dumps(nfl_block()))
    (ROOT / "bet-checker.html").write_text(html)
    print(f"bet-checker.html: {len(teams)} teams, {len(info['features'])} features, {len(html):,} bytes")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Matty Bets</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  /* Dark (default): sportsbook-style navy. body.light restores the previous look. */
  body {
    --bg: #0e1420; --card: #171e2c; --card2: #1f2838; --text: #f3f6fb; --muted: #9aa6b8; --border: #2a3448;
    --accent: #3d8bff; --accent-text: #ffffff; --input: #101827; --track: #263045;
    --green: #22e07a; --red: #ff4d5e; --grey: #8b95a7;
    --val-bg: rgba(34, 224, 122, .14); --val-fg: #3cf08f; --bad-bg: rgba(255, 77, 94, .15); --bad-fg: #ff6170;
    --fair-bg: rgba(139, 149, 167, .18); --fair-fg: #c6cdd8; --glow: 0 0 18px rgba(34, 224, 122, .55);
    --hero: #23304a; --hero-text: #ffffff; --hero-muted: #c2cbda; --hero-edge: linear-gradient(90deg, #22e07a, #3d8bff);
    --book-bar: #7c8aa3; --lift: 0 10px 24px rgba(0, 0, 0, .45);
  }
  body.light {
    --bg: #f4f5f7; --card: #ffffff; --card2: #f4f5f7; --text: #1d2430; --muted: #5b6573; --border: #dde1e7;
    --accent: #2f5fd0; --accent-text: #ffffff; --input: #ffffff; --track: #e3e6eb;
    --green: #2e9e4f; --red: #c43c3c; --grey: #9aa3af;
    --val-bg: #dff3e4; --val-fg: #17652d; --bad-bg: #fbe3e3; --bad-fg: #9b1c1c; --fair-bg: #e8eaee; --fair-fg: #3c4552;
    --glow: none; --hero: #1d2430; --hero-text: #ffffff; --hero-muted: #c9cfd8; --hero-edge: #1d2430;
    --book-bar: #8d97a6; --lift: 0 8px 18px rgba(29, 36, 48, .14);
  }
  * { box-sizing: border-box; }
  /* Type (Matty Bets), three levels, all local fonts:
     display: heavy condensed caps, ONLY for the brand, payouts, big percentages and team abbreviation chips;
     grotesque: normal-width Helvetica Neue at 600 to 700 for everything that reads as words (leg names, verdict
       chips, buttons, tabs, section headings and labels, demo cards);
     body: Avenir Next at 500 for running text. */
  body { --display: "Avenir Next Condensed", "Arial Narrow", "Helvetica Neue Condensed Bold", sans-serif;
         --grot: "Helvetica Neue", Helvetica, Arial, sans-serif;
         --body: "Avenir Next", Avenir, "Trebuchet MS", Verdana, sans-serif; }
  body { font: 500 16px/1.45 var(--body); margin: 0; color: var(--text); background: var(--bg); }
  main { max-width: 760px; margin: 0 auto; padding: 14px 14px 60px; }
  .num, .big, .pay, .stat b, .demo b, td, input, .odds, .barline .num { font-variant-numeric: tabular-nums lining-nums; }
  .display, .brand, .abbr, .pay, .big, .stat b {
    font-family: var(--display); font-weight: 900; letter-spacing: -.01em; }
  .brand, .abbr { text-transform: uppercase; }
  button, .chip, .legname, .demo b, .views button, #newslip, #refresh, h2, .payrow, summary, .tabs button {
    font-family: var(--grot); letter-spacing: 0; text-transform: none; }
  button { font-weight: 700; } .legname { font-weight: 700; } .demo b { font-weight: 700; }
  h2 { font-size: 21px; font-weight: 700; margin: 24px 0 10px; letter-spacing: -.005em; }
  h2 .muted { font-family: var(--body); font-size: 13px; letter-spacing: .02em; font-weight: 600; }
  .eyebrow, .stat .muted, .parlay .muted.lbl, label, th, .barline > span:first-child {
    font-family: var(--grot); text-transform: uppercase; letter-spacing: .08em; font-size: 11.5px; font-weight: 600; color: var(--muted); }
  .chip { letter-spacing: .05em; }
  .parlay .muted.lbl { color: var(--hero-muted); }

  /* sticky app bar: name, view tabs, New Slip, theme */
  .appbar { position: sticky; top: 0; z-index: 20; background: color-mix(in srgb, var(--bg) 92%, transparent);
            backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); }
  .appbar-in { max-width: 760px; margin: 0 auto; padding: 8px 14px; display: grid; grid-template-columns: auto auto 1fr auto auto auto; gap: 10px; align-items: center; }
  #sport { width: auto; min-height: 40px; padding: 4px 8px; font: 700 13px/1.2 var(--body); background: var(--card); color: var(--text);
           border: 1px solid var(--border); border-radius: 10px; max-width: 170px; }
  #sport option.soon { color: var(--muted); }
  label.toggle { display: inline-flex; align-items: center; gap: 8px; min-height: 44px; margin: 0; cursor: pointer; color: var(--text); }
  label.toggle input { width: 22px; height: 22px; min-height: 0; margin: 0; accent-color: var(--accent); }
  #themebtn .short { display: none; }
  .sportnote { max-width: 760px; margin: 0 auto; padding: 0 14px 8px; color: #ffc43d; font-size: 14px; font-weight: 700; }
  body.light .sportnote { color: #8a5a00; }
  .brand { font-size: 26px; line-height: 1; white-space: nowrap; } .brand span { color: var(--green); }
  .views { display: flex; gap: 4px; justify-content: center; background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 3px; }
  .views button { flex: 1; min-height: 40px; padding: 4px 12px; border: 0; border-radius: 9px; background: transparent; color: var(--muted);
                  font-size: 16px; font-weight: 700; }
  .views button.on { background: var(--accent); color: var(--accent-text); }
  .views .short { display: none; }
  #newslip { min-height: 40px; font-size: 15px; font-weight: 700; white-space: nowrap; }
  #refresh { min-height: 40px; font-size: 15px; font-weight: 700; white-space: nowrap; padding: 4px 12px; }
  .undo { position: fixed; left: 50%; bottom: 18px; transform: translateX(-50%); z-index: 50; display: flex; gap: 12px; align-items: center;
          background: var(--hero); color: var(--hero-text); border: 1px solid var(--border); border-radius: 14px; padding: 8px 8px 8px 16px;
          box-shadow: 0 10px 30px rgba(0, 0, 0, .45); font-weight: 700; max-width: calc(100vw - 24px); }
  .undo button { min-height: 40px; }
  .lede { color: var(--muted); font-size: 14px; }
  .muted { color: var(--muted); font-size: 13px; } .warn { color: var(--bad-fg); font-size: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px; margin-bottom: 12px; }
  button, select, input, textarea { font: inherit; }
  button { font-family: var(--grot); font-weight: 700; }
  button { min-height: 44px; padding: 8px 14px; border-radius: 10px; border: 1px solid var(--accent); background: var(--accent); color: var(--accent-text);
           cursor: pointer; font-weight: 600; transition: transform .08s ease, filter .12s ease, box-shadow .12s ease, background .12s ease; }
  button:hover { filter: brightness(1.12); } button:active { transform: translateY(1px) scale(.98); filter: brightness(.95); }
  button:disabled { opacity: .45; cursor: default; }
  button.ghost { background: transparent; color: var(--accent); } button.ghost:hover { background: color-mix(in srgb, var(--accent) 12%, transparent); }
  button.small { min-height: 36px; padding: 4px 12px; font-size: 14px; }
  button.danger { border-color: var(--bad-fg); color: var(--bad-fg); background: transparent; } button.danger.armed { background: var(--bad-fg); color: #fff; }
  #themebtn { min-height: 40px; padding: 4px 10px; font-size: 13px; background: var(--card); color: var(--text); border-color: var(--border); white-space: nowrap; }
  input, select, textarea { min-height: 44px; padding: 8px 10px; border: 1px solid var(--border); border-radius: 10px; background: var(--input); color: var(--text); width: 100%; }
  input:focus, select:focus, textarea:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
  textarea { min-height: 88px; resize: vertical; }
  label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 4px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; } .grid .full { grid-column: 1 / -1; }
  .seg { display: flex; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
  .seg button { flex: 1; border: 0; border-radius: 0; background: var(--input); color: var(--text); min-height: 42px; }
  .seg button.on { background: var(--accent); color: var(--accent-text); }
  .chip { display: inline-block; font-weight: 700; font-size: 15px; padding: 6px 12px; border-radius: 10px; letter-spacing: .04em; white-space: nowrap; border: 1px solid transparent; }
  .chip.value { background: var(--val-bg); color: var(--val-fg); border-color: var(--val-fg); box-shadow: var(--glow); }
  .chip.bad { background: var(--bad-bg); color: var(--bad-fg); border-color: var(--bad-fg); }
  .chip.fair { background: var(--fair-bg); color: var(--fair-fg); border-color: var(--fair-fg); }

  /* the slip: legs stacked inside one card, payout row at the bottom */
  .slipcard { padding: 0; overflow: hidden; }
  .leglist { max-height: 60vh; overflow-y: auto; overscroll-behavior: contain; -webkit-overflow-scrolling: touch; }
  .pay, .big { overflow-wrap: anywhere; min-width: 0; } .pgrid > div { min-width: 0; }
  .parlay .pay.long, .payrow .pay.long { font-size: 30px; } .parlay .pay.xlong { font-size: 24px; }
  .parlay .big.long { font-size: 22px; } .parlay .big.xlong { font-size: 19px; }
  .toomany { margin: 8px 0 4px; padding: 8px 10px; border-radius: 10px; background: rgba(255, 196, 61, .14); color: #ffc43d; font-weight: 700; font-size: 14px; }
  body.light .toomany { background: #fff3d6; color: #8a5a00; }
  .already { margin-top: 6px; color: var(--muted); }
  .legrow { padding: 14px 14px 12px; border-top: 1px solid var(--border); border-left: 5px solid var(--grey); }
  .legrow:first-child { border-top: 0; }
  .legrow.value { border-left-color: var(--green); } .legrow.bad { border-left-color: var(--red); } .legrow.fair { border-left-color: var(--grey); }
  .legtop { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
  .legid { display: flex; gap: 10px; align-items: center; min-width: 0; }
  .abbr { flex: none; min-width: 58px; text-align: center; font-size: 20px; font-weight: 900; letter-spacing: .03em; padding: 6px 6px;
          border-radius: 10px; background: var(--card2); border: 1px solid var(--border); }
  .legname { font-size: 20px; line-height: 1.2; } .legname .odds { color: var(--muted); font-weight: 700; font-size: 16px; }
  .nums { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0 6px; }
  .stat { background: var(--card2); border-radius: 10px; padding: 8px 10px; } .stat b { display: block; font-size: 23px; font-weight: 900; line-height: 1.15; }
  .stat b.up { color: var(--val-fg); } .stat b.down { color: var(--bad-fg); }
  .bars { margin: 8px 0 8px; } .barline { display: grid; grid-template-columns: 52px 1fr minmax(52px, auto); gap: 8px; align-items: center; font-size: 12px; color: var(--muted); margin: 3px 0; }
  .bar { height: 9px; border-radius: 5px; background: var(--track); overflow: hidden; } .bar i { display: block; height: 100%; border-radius: 5px; }
  .bar i.model.value { background: var(--green); } .bar i.model.bad { background: var(--red); } .bar i.model.fair { background: var(--grey); }
  .bar i.book { background: var(--book-bar); } .barline .num { text-align: right; color: var(--text); font-weight: 700; }
  .fine { color: var(--muted); font-size: 13px; }
  .rowctl { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; }
  .rowctl .seg { width: 150px; } .rowctl input { width: 110px; } .rowctl label { margin: 0; }
  details { margin-top: 8px; } summary { cursor: pointer; color: var(--accent); font-size: 14px; min-height: 32px; }
  .payrow { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 14px; border-top: 2px solid var(--border);
            background: var(--card2); font-weight: 700; font-size: 17px; } .payrow .pay { font-size: 24px; font-weight: 900; }
  .slipactions { display: flex; flex-wrap: wrap; gap: 8px; padding: 0 14px 14px; background: var(--card2); }

  /* parlay header: the brightest card */
  .parlay { background: var(--hero); color: var(--hero-text); border: 0; position: relative; overflow: hidden; padding-top: 18px; }
  .parlay::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px; background: var(--hero-edge); }
  .parlay .muted { color: var(--hero-muted); }
  .parlay .big { font-size: 28px; font-weight: 900; line-height: 1.1; } .parlay .pay { font-size: 40px; font-weight: 900; line-height: 1.05; letter-spacing: -.02em; }
  .parlay .barline { color: var(--hero-muted); } .parlay .barline .num { color: var(--hero-text); }
  .pgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 8px 0; }

  .demos { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .demo { text-align: left; background: var(--card); color: var(--text); border: 1px solid var(--border); display: block; width: 100%; border-radius: 14px; padding: 12px 14px; }
  .demo:hover { transform: translateY(-3px); box-shadow: var(--lift); filter: none; border-color: var(--accent); }
  .demo .chip { font-size: 14px; padding: 3px 9px; margin-top: 8px; } .demo b { font-size: 18px; }
  .picklist { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; } .picklist button { min-height: 38px; font-size: 14px; }
  table { border-collapse: collapse; width: 100%; font-size: 14px; } th, td { text-align: left; padding: 6px 6px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { font-size: 12px; color: var(--muted); } .logwrap { overflow-x: auto; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; } .tabs button { flex: 1; min-width: 90px; }
  .honesty { border-left: 4px solid var(--accent); font-size: 14px; line-height: 1.5; color: var(--text); }
  .honesty b { color: var(--text); }
  .hidden { display: none !important; }
  .facts { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; } .facts .stat b { font-size: 26px; }
  .chip.check { background: rgba(255, 196, 61, .16); color: #ffc43d; border-color: #ffc43d; font-size: 14px; margin-top: 6px; }
  body.light .chip.check { background: #fff3d6; color: #8a5a00; border-color: #8a5a00; }
  @media (max-width: 620px) {
    .appbar-in { grid-template-columns: auto 1fr auto auto; padding: 8px 10px; gap: 6px; }
    #sport { grid-column: 1; grid-row: 1; max-width: 160px; font-size: 13px; } .brand { grid-column: 2 / 4; grid-row: 1; font-size: 22px; text-align: center; }
    #themebtn { grid-column: 4; grid-row: 1; padding: 4px 10px; }
    .views { grid-column: 1 / 3; grid-row: 2; } .views button { padding: 4px 6px; font-size: 15px; }
    #refresh { grid-column: 3; grid-row: 2; padding: 4px 8px; font-size: 14px; }
    #newslip { grid-column: 4; grid-row: 2; padding: 4px 8px; font-size: 14px; }
    #themebtn .long { display: none; } #themebtn .short { display: inline; }
    .views .long { display: none; } .views .short { display: inline; }
  }
  @media (max-width: 520px) {
    .grid, .demos { grid-template-columns: 1fr; } .legname { font-size: 18px; } .abbr { font-size: 17px; min-width: 50px; }
    .chip { font-size: 14px; padding: 5px 9px; } .stat b { font-size: 20px; } .parlay .pay { font-size: 36px; }
    .legtop { flex-wrap: wrap; }
  }
</style>
</head>
<body>
<header class="appbar"><div class="appbar-in">
  <select id="sport" aria-label="Sport"></select>
  <h1 class="brand" style="margin:0">Matty <span>Bets</span></h1>
  <nav class="views" aria-label="Views">
    <button data-view="slip" class="on">Slip</button>
    <button data-view="log"><span class="long">Bet Log</span><span class="short">Log</span></button>
    <button data-view="model">Model</button>
  </nav>
  <button id="refresh" class="ghost" title="Reload the slip and log from this browser's saved copy">Refresh</button>
  <button id="newslip">New Slip</button>
  <button id="themebtn" class="small" title="Switch theme">Light Mode</button>
</div><div class="sportnote hidden" id="sportnote"></div></header>
<div class="undo hidden" id="undo" role="status"><span id="undotext"></span><button class="small" id="undobtn">Undo</button></div>
<main>
<section data-viewpanel="slip">
  <h2 style="margin-top:12px">Your Slip</h2>
  <div id="parlay"></div>
  <div id="slip"></div>

  <div class="card">
    <div class="tabs">
      <button class="ghost" data-tab="paste">Paste Slip</button>
      <button class="ghost" data-tab="file">Upload CSV</button>
      <button class="ghost" data-tab="hand">Add One Leg</button>
    </div>
    <div data-panel="paste">
      <label for="pastebox">Paste Your Bet Slip</label>
      <p class="muted" style="margin:0 0 6px">Copy the slip from theScore, DraftKings or any book and paste it as is, or type one leg per line: "Tennessee -4.5 -110", "Miami ML -230".</p>
      <textarea id="pastebox" rows="8" placeholder="BYU&#10;Moneyline&#10;Indiana @ BYU&#10;-130&#10;&#10;Tennessee&#10;Spread&#10;Iowa @ Tennessee&#10;-4.5 -110&#10;&#10;or one line per leg: Miami ML -230"></textarea>
      <div class="rowctl"><button id="pasteadd">Add These Legs</button>
        <label class="toggle" for="replaceslip"><input type="checkbox" id="replaceslip"> Replace Slip</label></div>
      <div id="pastemsg"></div>
    </div>
    <div data-panel="file" class="hidden">
      <label for="csvfile">Choose a CSV File</label>
      <p class="muted" style="margin:0 0 6px">Columns team, type, line, odds, or the lines.csv layout (game, date, favorite, spread, moneyline). Read in this browser, never uploaded.</p>
      <input id="csvfile" type="file" accept=".csv,text/csv">
      <div id="filemsg"></div>
    </div>
    <div data-panel="hand" class="hidden">
      <div class="grid">
        <div class="full"><label for="teamq">Team You Are Betting On</label>
          <input id="teamq" autocomplete="off" placeholder="Type a few letters, for example tenn"><div class="picklist" id="teamlist"></div>
          <div class="muted" id="teaminfo"></div></div>
        <div class="full hidden" id="oppbox"><label for="oppq">Opponent (No Upcoming Game Listed)</label>
          <input id="oppq" autocomplete="off" placeholder="opponent"><div class="picklist" id="opplist"></div></div>
        <div class="full"><label>Bet Type</label><div class="seg" id="handtype"><button data-v="spread" class="on">Spread</button><button data-v="moneyline">Moneyline</button></div></div>
        <div id="handlinebox"><label for="handline" id="handlinelabel">Line</label><input id="handline" type="number" step="0.5" inputmode="decimal" placeholder="-4.5"></div>
        <div><label for="handodds">Odds (American)</label><input id="handodds" type="number" step="1" inputmode="numeric" value="-110"></div>
        <div class="full"><button id="handadd">Add to Slip</button> <span id="handmsg" class="warn"></span></div>
      </div>
    </div>
  </div>

  <h2>Dec 18-19 CFP Games <span class="muted">Tap to Add</span></h2>
  <div class="demos" id="demos"></div>
  <h2 id="nfldemohead" class="hidden">NFL Week 14 <span class="muted">Tap to Add</span></h2>
  <div class="demos" id="nfldemos"></div>

  <p class="lede">A value verdict is not proof of an edge: the model misses single games by about 17 points. See the Model tab.</p>
</section>

<section data-viewpanel="log" class="hidden">
  <h2 style="margin-top:12px">Bet Log</h2>
  <p class="lede">Saved in this browser only.</p>
  <div class="card">
    <p class="muted" id="tally"></p>
    <div class="logwrap"><table><thead><tr><th>Game Date</th><th>Leg</th><th>Model</th><th>Book</th><th>Edge</th><th>Verdict</th><th>Result</th></tr></thead><tbody id="log"></tbody></table></div>
    <div class="rowctl"><button class="danger small" id="clear">Clear Log</button></div>
  </div>
</section>

<section data-viewpanel="model" class="hidden">
  <h2 style="margin-top:12px">The Model</h2>
  <h2>College Football</h2>
  <div class="card"><div class="facts" id="facts"></div><p class="muted" id="sub" style="margin:10px 0 0"></p></div>
  <div id="nflcard" class="hidden"><h2>NFL</h2>
  <div class="card"><div class="facts" id="nflfacts"></div><p class="muted" id="nflsub" style="margin:10px 0 0"></p></div></div>

  <div class="card honesty"><b>Read This Before Trusting a Verdict.</b> Numbers only. This page places no bets and fetches nothing. The model misses single-game margins by about 17 points (one residual SD), so a value verdict is not proof of an edge. Verdicts: value when the model is at least 3 percentage points above the book's implied probability, bad value when at least 3 below, fair in between.</div>
</section>
</main>
<script>
const MODEL = /*MODEL*/null;
const TEAMS = /*TEAMS*/null;
const DEMO = /*DEMO*/null;
const GAMES = /*GAMES*/null;
const NFL = /*NFL*/null;              // NFL model, teams (by full name), aliases, upcoming games, demo week
const NAMES = Object.keys(TEAMS);
const NFL_NAMES = NFL ? Object.keys(NFL.teams) : [];
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------- the model (unchanged from the first version of this page)
function erf(x) {            // Abramowitz-Stegun 7.1.26, error below 1.5e-7
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const cdf = x => 0.5 * (1 + erf(x / Math.SQRT2));
const probAbove = (margin, line, sd = MODEL.sd) => 1 - cdf((line - margin) / sd);   // P(actual margin > line)
const implied = o => o < 0 ? -o / (-o + 100) : 100 / (o + 100);
const decimalOdds = o => o < 0 ? 1 + 100 / -o : 1 + o / 100;
const pct = p => (100 * p).toFixed(1) + "%";
const pctTiny = p => p < 1e-6 ? "effectively 0%" : p < 0.001 ? "<0.1%" : pct(p);      // for combined parlay chances
function money(x) {                                  // $1,234.56 below a million, then $12.5M, $4.2B, $3.1T, $86.7Q
  if (!isFinite(x)) return "too large to show";
  if (x < 1e6) return "$" + x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const units = [[1e15, "Q"], [1e12, "T"], [1e9, "B"], [1e6, "M"]];
  const [v, u] = units.find(([v]) => x >= v);
  const n = x / v;
  return n >= 1e4 ? "$" + x.toExponential(1).replace("e+", "e") : "$" + (n >= 100 ? n.toFixed(0) : n.toFixed(1)) + u;
}
const barPct = p => p < 1e-6 ? "~0%" : p < 0.001 ? "<0.1%" : pct(p);                  // short form beside the bars
const payClass = t => t.length > 10 ? " xlong" : t.length > 8 ? " long" : "";
const sgn = x => (x >= 0 ? "+" : "") + x;
function miles(a, b) {
  const r = Math.PI / 180, dlat = (b.lat - a.lat) * r, dlon = (b.lon - a.lon) * r;
  const q = Math.sin(dlat / 2) ** 2 + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.sin(dlon / 2) ** 2;
  return 3958.8 * 2 * Math.asin(Math.sqrt(q));
}
function features(home, away, neutral) {
  const H = TEAMS[home], A = TEAMS[away], f = {};
  const d = (k) => (H[k] == null || A[k] == null) ? null : H[k] - A[k];
  const net = (t, o, dd) => (t[o] == null || t[dd] == null) ? null : t[o] - t[dd];
  const nd = (o, dd) => { const a = net(H, o, dd), b = net(A, o, dd); return a == null || b == null ? null : a - b; };
  f.mov_elo_diff = H.elo - A.elo + (neutral ? 0 : 50);
  f.ls_diff = d("ls"); f.off_diff = d("off"); f.def_diff = d("def");
  f.ppa_diff = nd("off_ppa", "def_ppa"); f.off_ppa_diff = d("off_ppa");
  f.def_ppa_diff = (H.def_ppa == null || A.def_ppa == null) ? null : -H.def_ppa + A.def_ppa;
  f.success_rate_diff = nd("off_sr", "def_sr"); f.explosiveness_diff = nd("off_expl", "def_expl");
  f.havoc_diff = (net(H, "def_havoc", "off_havoc") == null || net(A, "def_havoc", "off_havoc") == null) ? null :
                 net(H, "def_havoc", "off_havoc") - net(A, "def_havoc", "off_havoc");
  f.matchup_home = (H.off_ppa == null || A.def_ppa == null) ? null : H.off_ppa + A.def_ppa;
  f.matchup_away = (A.off_ppa == null || H.def_ppa == null) ? null : A.off_ppa + H.def_ppa;
  if (!neutral && H.lat != null && A.lat != null) {
    f.away_travel_mi = miles(A, H);
    f.tz_diff = Math.abs(Math.round(H.lon / 15) - Math.round(A.lon / 15));
  } else { f.away_travel_mi = null; f.tz_diff = null; }
  f.neutral_site = neutral ? 1 : 0;
  const filled = [];
  for (const k in MODEL.coef) if (f[k] == null) { f[k] = MODEL.fill[k]; filled.push(k); }
  return { f, filled };
}
function homeMargin(home, away, neutral) {
  const { f, filled } = features(home, away, neutral);
  let m = MODEL.intercept;
  for (const k in MODEL.coef) m += MODEL.coef[k] * f[k];
  return { m, filled };
}

// ---------- display helpers (redesign): team abbreviations and probability bars
const ABBR = { "Tennessee": "TENN", "Miami": "MIA", "Texas": "TEX", "Indiana": "IND", "BYU": "BYU", "Iowa": "IOWA",
  "Boise State": "BSU", "Texas Tech": "TTU", "Alabama": "BAMA", "Ohio State": "OSU", "Michigan": "MICH", "Georgia": "UGA",
  "LSU": "LSU", "Oregon": "ORE", "Notre Dame": "ND", "Penn State": "PSU", "USC": "USC", "Clemson": "CLEM",
  "Florida State": "FSU", "Florida": "UF", "Oklahoma": "OU", "Texas A&M": "TAMU", "Ole Miss": "MISS", "Auburn": "AUB",
  "Washington": "UW", "Utah": "UTAH", "Arizona State": "ASU", "Kansas State": "KSU", "SMU": "SMU", "Army": "ARMY",
  "Navy": "NAVY", "Cincinnati": "CIN", "UConn": "CONN", "Miami (OH)": "M-OH", "Mississippi State": "MSST",
  "Oklahoma State": "OKST", "Michigan State": "MSU", "Iowa State": "ISU", "North Carolina": "UNC", "NC State": "NCST",
  "South Carolina": "SCAR", "Kentucky": "UK", "Missouri": "MIZZ", "Arkansas": "ARK", "Vanderbilt": "VAN",
  "Wisconsin": "WIS", "Nebraska": "NEB", "Minnesota": "MINN", "Illinois": "ILL", "Northwestern": "NW", "Purdue": "PUR",
  "Maryland": "MD", "Rutgers": "RUTG", "UCLA": "UCLA", "Louisville": "LOU", "Virginia Tech": "VT", "Georgia Tech": "GT",
  "Boston College": "BC", "Wake Forest": "WAKE", "Syracuse": "SYR", "Pittsburgh": "PITT", "Duke": "DUKE",
  "West Virginia": "WVU", "Kansas": "KU", "TCU": "TCU", "Baylor": "BAY", "Houston": "HOU", "UCF": "UCF",
  "Colorado": "COLO", "Arizona": "ARIZ", "Tulane": "TULN", "Memphis": "MEM", "James Madison": "JMU",
  "Florida Atlantic": "FAU", "Florida International": "FIU", "Middle Tennessee": "MTSU", "Western Kentucky": "WKU",
  "Georgia Southern": "GASO", "Jacksonville State": "JVST", "Texas State": "TXST", "Fresno State": "FRES",
  "San Diego State": "SDSU", "San José State": "SJSU", "Western Michigan": "WMU", "Central Michigan": "CMU",
  "Eastern Michigan": "EMU", "Northern Illinois": "NIU", "Ball State": "BALL", "Kent State": "KENT", "Bowling Green": "BGSU",
  "North Texas": "UNT", "South Alabama": "USA", "App State": "APP", "Appalachian State": "APP", "Louisiana": "ULL",
  "Kennesaw State": "KENN", "Sam Houston": "SHSU", "New Mexico State": "NMSU", "Utah State": "USU", "Colorado State": "CSU",
  "Washington State": "WSU", "Oregon State": "ORST", "Air Force": "AF", "Hawai'i": "HAW", "UNLV": "UNLV", "UTSA": "UTSA",
  "UTEP": "UTEP", "Old Dominion": "ODU", "Coastal Carolina": "CCU", "Georgia State": "GAST", "Arkansas State": "ARST",
  "Louisiana Tech": "LT", "Southern Miss": "USM", "Toledo": "TOL", "Buffalo": "BUFF", "Akron": "AKR", "Ohio": "OHIO",
  "Massachusetts": "MASS", "Liberty": "LIB", "Delaware": "DEL", "Missouri State": "MOST", "Charlotte": "CLT",
  "East Carolina": "ECU", "South Florida": "USF", "Temple": "TEM", "Tulsa": "TLSA", "Rice": "RICE", "UAB": "UAB" };
const abbr = n => (NFL && NFL.teams[n] ? NFL.teams[n].code : null) || ABBR[n] || n.replace(/[^A-Za-z]/g, "").slice(0, 4).toUpperCase();
function bars(model, book, cls) {
  return `<div class="bars" aria-hidden="true">
    <div class="barline"><span>Model</span><div class="bar"><i class="model ${cls}" style="width:${(100 * model).toFixed(1)}%"></i></div><span class="num">${pct(model)}</span></div>
    <div class="barline"><span>Book</span><div class="bar"><i class="book" style="width:${(100 * book).toFixed(1)}%"></i></div><span class="num">${pct(book)}</span></div></div>`;
}

// ---------- NFL model (v1 ridge): the same kind of formula as college, with NFL team values
function nflGame(home, away) {
  return NFL.games.find(g => (g.home === home && g.away === away) || (g.home === away && g.away === home)) || null;
}
function nflFeatures(home, away, neutral) {
  const H = NFL.teams[home], A = NFL.teams[away], M = NFL.model, f = {};
  const d = k => (H[k] == null || A[k] == null) ? null : H[k] - A[k];
  const ok = [H.off_epa, H.def_epa, A.off_epa, A.def_epa].every(x => x != null);
  const net = (o, dd) => [H[o], H[dd], A[o], A[dd]].some(x => x == null) ? null : (H[o] - H[dd]) - (A[o] - A[dd]);
  f.mov_elo_diff = H.elo - A.elo + (neutral ? 0 : M.hfa);
  f.ls_diff = d("ls"); f.off_diff = d("off"); f.def_diff = d("def");
  f.epa_diff = net("off_epa", "def_epa"); f.off_epa_diff = d("off_epa");
  f.def_epa_diff = ok ? -H.def_epa + A.def_epa : null;
  f.success_rate_diff = net("off_sr", "def_sr"); f.explosiveness_diff = net("off_expl", "def_expl");
  f.matchup_home = ok ? H.off_epa + A.def_epa : null; f.matchup_away = ok ? A.off_epa + H.def_epa : null;
  const g = nflGame(home, away);
  f.rest_diff = g && g.rest_diff != null ? (g.home === home ? g.rest_diff : -g.rest_diff) : null;
  f.neutral_site = neutral ? 1 : 0;
  f.indoor = g ? g.indoor : (!neutral && H.indoor_share > 0.5 ? 1 : 0);
  f.wind_mph = f.indoor ? 0 : null; f.temp_f = null; f.precip_in = f.indoor ? 0 : null;
  const filled = [];
  for (const k in M.coef) if (f[k] == null) { f[k] = M.fill[k]; filled.push(k); }
  return { f, filled };
}
function nflHomeMargin(home, away, neutral) {
  const { f, filled } = nflFeatures(home, away, neutral);
  let m = NFL.model.intercept;
  for (const k in NFL.model.coef) m += NFL.model.coef[k] * f[k];
  return { m, filled };
}
// One place that knows each live sport: its model, teams, schedule and names. Legs saved before NFL existed have
// no sport and are college football.
const SPORTDATA = { cfb: { model: MODEL, teams: TEAMS, games: GAMES, names: NAMES, unit: "FBS teams", homeMargin } };
if (NFL) SPORTDATA.nfl = { model: NFL.model, teams: NFL.teams, games: NFL.games, names: NFL_NAMES, unit: "NFL teams", homeMargin: nflHomeMargin };
const SD = sp => SPORTDATA[sp || "cfb"] || SPORTDATA.cfb;

// ---------- legs
// A leg: sport, team bet on, opponent, where the team plays (home, away, neutral), type, line (spread only), odds, date.
function teamMargin(team, opp, where, sp) {
  const hm = SD(sp).homeMargin;
  if (where === "neutral") {        // no home side: average the two orientations so neither team gets the home intercept
    const a = hm(team, opp, true), b = hm(opp, team, true);
    return { m: (a.m - b.m) / 2, filled: [...new Set([...a.filled, ...b.filled])] };
  }
  if (where === "home") return hm(team, opp, false);
  const r = hm(opp, team, false);
  return { m: -r.m, filled: r.filled };
}
function verdictFor(edge) { return edge >= 0.03 ? ["VALUE", "value"] : edge <= -0.03 ? ["BAD VALUE", "bad"] : ["FAIR", "fair"]; }
function evaluate(leg) {
  const D = SD(leg.sport);
  if (!leg.opp || !D.teams[leg.opp] || !D.teams[leg.team]) return null;
  const { m, filled } = teamMargin(leg.team, leg.opp, leg.where, leg.sport);
  const sd = D.model.sd;
  const win = probAbove(m, 0, sd);
  const cover = leg.type === "spread" ? probAbove(m, -leg.line, sd) : null;
  const p = leg.type === "spread" ? cover : win, imp = implied(leg.odds), edge = p - imp;
  const [verdict, cls] = verdictFor(edge);
  return { m, lo: m - sd, hi: m + sd, sd, win, cover, p, imp, edge, verdict, cls, filled };
}
const legText = l => l.type === "spread" ? `${l.team} ${l.line === 0 ? "pick" : sgn(l.line)}` : `${l.team} ML`;
const oddsText = o => sgn(o);
function findGame(team, sp) { return SD(sp || sport).games.find(g => g.home === team || g.away === team) || null; }
const gameOf = (a, b, sp) => SD(sp || sport).games.find(x => (x.home === a && x.away === b) || (x.home === b && x.away === a));
function newLeg(team, type, line, odds, extra) {
  const sp = (extra && extra.sport) || sport;
  const leg = { id: Math.random().toString(36).slice(2), sport: sp, team, type, line: type === "spread" ? line : null, odds,
                opp: null, where: "home", date: null, game: "", notes: [] };
  const g = findGame(team, sp);
  if (g) {
    leg.opp = g.home === team ? g.away : g.home;
    leg.where = g.neutral ? "neutral" : (g.home === team ? "home" : "away");
    leg.date = g.date; leg.game = g.name;
  }
  return Object.assign(leg, extra || {});
}

// ---------- paste (paste fix): reads real sportsbook slips, where one leg spans several lines, and the
// one-line form "Tennessee -4.5 -110". Lines are grouped into leg blocks (a blank line or a new team line starts a
// new block); each block becomes one leg or one short error.
const ALIASES = { "miami fl": "Miami", "miami (fl)": "Miami", "miami florida": "Miami", "miami (florida)": "Miami",
  "miami oh": "Miami (OH)", "miami ohio": "Miami (OH)", "miami (ohio)": "Miami (OH)", "hawaii": "Hawai'i",
  "san jose state": "San José State", "san jose st": "San José State", "appalachian state": "App State",
  "texas a and m": "Texas A&M", "texas am": "Texas A&M", "connecticut": "UConn", "mississippi": "Ole Miss",
  "southern mississippi": "Southern Miss", "fiu": "Florida International", "fau": "Florida Atlantic",
  "usf": "South Florida", "ucf knights": "UCF", "north carolina state": "NC State", "byu cougars": "BYU",
  "brigham young": "BYU", "southern california": "USC", "louisiana lafayette": "Louisiana", "ul lafayette": "Louisiana",
  "louisiana monroe": "UL Monroe", "ulm": "UL Monroe", "massachusetts": "UMass", "umass": "UMass" };
const normName = s => s.toLowerCase().replace(/\./g, "").replace(/\s+/g, " ").trim().replace(/ st$/, " state");
const KEYCACHE = {};
function keysFor(sp) {               // every spelling we accept for the sport, mapped to the model's name; longest first
  if (KEYCACHE[sp]) return KEYCACHE[sp];
  const k = {}, D = SD(sp), al = sp === "nfl" ? NFL.aliases : ALIASES;
  for (const n of D.names) k[normName(n)] = n;
  for (const a in al) if (D.teams[al[a]]) k[a] = al[a];
  return (KEYCACHE[sp] = Object.keys(k).sort((a, b) => b.length - a.length).map(a => [a, k[a]]));
}
function resolveTeam(text) {         // whole text is a team name
  const t = normName(text);
  const hit = keysFor(sport).find(([a]) => a === t);
  return hit ? hit[1] : null;
}
function matchTeam(text) {           // text starts with a team name: [model name, rest of the text]
  const t = text.toLowerCase().replace(/\s+/g, " ").trim();
  for (const [a, n] of keysFor(sport)) {
    for (const cand of [a, a.replace(/ state$/, " st"), a.replace(/ state$/, " st.")]) {
      if (t === cand || t.startsWith(cand + " ")) return [n, text.trim().slice(cand.length).trim()];
    }
  }
  return null;
}
const IGNORE = /^(\$|\$?\s*\d+\.\d\d|stake.*|place bet.*|to win.*|to pay.*|total.*|payout.*|wager.*|risk.*|remove( all)?|clear( all)?|bet ?slip|singles|parlay|straight( bet)?|odds|edit|open bets?|my bets|settled|cash ?out.*|bet id.*|ticket.*)$/i;
const TYPE_RE = /^(moneyline|money line|ml|spread|point spread|handicap)(\s+([+-]?\d+(\.\d+)?|pk|pick))?$/i;
const NUM_RE = /^[+-]?\d+(\.\d+)?$/;
function lineKind(line) {
  if (!line) return { kind: "blank" };
  if (IGNORE.test(line)) return { kind: "ignore" };
  const tm = line.match(TYPE_RE);
  if (tm) return { kind: "type", type: /^(spread|point|handicap)/i.test(tm[1]) ? "spread" : "moneyline",
                   num: tm[3] == null ? null : /^p/i.test(tm[3]) ? 0 : parseFloat(tm[3]) };
  const parts = line.split(/\s+(?:@|at|vs\.?|v)\s+/i);
  if (parts.length === 2) {
    // An "@" line is either the matchup ("Baylor @ Missouri") or, in bowl slips, the venue ("Texas Bowl @ Houston, TX").
    // The caller decides: the first "@" line in a block is the matchup, later ones are venue. A line that names a
    // bowl or similar event is venue wherever it appears.
    const neutral = /\svs\.?\s|\sv\s/i.test(line);
    const side = x => resolveTeam(x) || (matchTeam(x) || [null])[0];   // also allows mascots: "Iowa Hawkeyes"
    const a = side(parts[0]), h = side(parts[1]);
    if (a && h && /\d/.test(parts[1])) return { kind: "other" };       // "Iowa vs Tennessee -205": left to the fallback
    const venueLike = /\b(bowl|classic|championship|kickoff|playoff|showdown|series|stadium|field|dome|center)\b/i.test(parts[0]);
    const venue = `${parts[0]}, ${parts[1].replace(/\s([A-Z]{2})$/, ", $1")}`;
    return { kind: "at", away: a, home: h, awayName: parts[0], homeName: parts[1], neutral, venueLike, venue };
  }
  const toks = line.split(/\s+/);
  if (toks.every(x => NUM_RE.test(x) || /^(pk|pick|ml)$/i.test(x))) return { kind: "nums", toks };
  const m = matchTeam(line);
  if (m) return { kind: "team", team: m[0], toks: m[1] ? m[1].split(/\s+/) : [] };
  return { kind: "other" };
}
function readBlock(b) {
  const name = b.team || `"${b.lines[0]}"`;
  const fail = why => ({ error: `Could not read the ${name} leg: ${why}.` });
  // a team in the matchup that the model does not rate: say so, before looking at odds
  if (b.matchup && (!b.matchup.away || !b.matchup.home)) {
    const missing = [!b.matchup.away && b.matchup.awayName, !b.matchup.home && b.matchup.homeName].filter(Boolean).join(" and ");
    return { error: `Could not check the ${b.team || "pasted"} leg: ${missing} ${missing.includes(" and ") ? "are" : "is"} not in the model (it rates ${SD(sport).names.length} ${SD(sport).unit}), so this leg can't be checked.` };
  }
  if (!b.team) return { error: `Could not read "${b.lines[0]}": no team in the model matches that name.` };
  let type = b.type, line = null, odds = null, ml = false;
  const nums = [];
  for (const t of b.toks) {
    if (/^ml$/i.test(t)) ml = true;
    else if (/^(pk|pick)$/i.test(t)) nums.push(["line", 0]);
    else if (NUM_RE.test(t)) { const v = parseFloat(t); nums.push([Number.isInteger(v) && Math.abs(v) >= 100 ? "odds" : "line", v]); }
    else if (/\d/.test(t)) return fail(`"${t}" is not a line or odds`);
  }
  if (ml && !type) type = "moneyline";
  if (b.typeNum != null) nums.unshift(["line", b.typeNum]);
  // a pair "-4.5 -110" is line then odds; otherwise each number is classed by size
  for (const [k, v] of nums) {
    if (k === "odds" && odds == null) odds = v;
    else if (k === "line" && line == null && type !== "moneyline") line = v;
    else if (k === "line" && odds == null && line != null) return fail(`${v} is not American odds (use -110 or +150)`);
    else if (k === "line" && type === "moneyline") return fail(`${v} is not American odds (use -110 or +150)`);
  }
  if (!type) type = line != null ? "spread" : "moneyline";
  const notes = [];
  if (type === "spread" && line == null) return fail("it says Spread but no spread number was found (for example Tennessee -4.5)");
  if (odds == null) {
    if (b.single && type === "spread") { odds = -110; notes.push("no odds given, -110 assumed"); }
    else return fail("no odds found");
  }
  if (type === "spread" && Math.abs(line) > 70) return fail(`a spread of ${line} looks wrong`);
  const extra = { notes };
  if (b.matchup) {
    const { away, home } = b.matchup;
    if (b.team !== away && b.team !== home) return fail(`${b.team} is not in the game ${away} @ ${home}`);
    const g = gameOf(home, away);
    extra.opp = b.team === home ? away : home;
    extra.where = (g && g.neutral) || b.matchup.neutral || b.venue ? "neutral" : (b.team === home ? "home" : "away");
    extra.date = g ? g.date : null; extra.game = b.venue || (g ? g.name : "");
  } else if (b.venue) { extra.where = "neutral"; extra.game = b.venue; }
  if (b.venue) extra.notes.push(`neutral site (${b.venue}): no home advantage`);
  return { leg: newLeg(b.team, type, type === "spread" ? line : null, odds, extra) };
}
const cleanPaste = text => text.replace(/[\u2212\u2012\u2013\u2014\uFE63\uFF0D]/g, "-").replace(/\u00a0/g, " ")
  .replace(/\(\s*([+-]?\d+(\.\d+)?)\s*\)/g, " $1 ").replace(/(\d),(\d{3})/g, "$1$2").replace(/,/g, " ");
function parseSlip(text) {
  const strict = parseStrict(text);
  if (strict.legs.length) return strict;
  const loose = parseLoose(text);
  return loose.legs.length ? loose : strict;
}

// Tolerant fallback for messy pastes (DraftKings and the like), used only when the strict block parse finds no
// legs: find every team name and every American odds number anywhere in the text, then give each odds number the
// nearest team within 3 lines. If both teams of a game are near and the pick is unclear, take the closer one and
// mark the leg CHECK ME.
function parseLoose(text) {
  const lines = cleanPaste(text).split(/\r?\n/).map(l => l.replace(/\s+/g, " ").trim());
  const mentions = [], odds = [];
  lines.forEach((line, li) => {
    const low = line.toLowerCase(), taken = new Array(low.length).fill(false);
    for (const [a, n] of keysFor(sport)) {          // longest names first, no overlaps
      let from = 0, at;
      while ((at = low.indexOf(a, from)) >= 0) {
        const end = at + a.length, okL = at === 0 || /[^a-z0-9]/.test(low[at - 1]), okR = end === low.length || /[^a-z0-9]/.test(low[end]);
        if (okL && okR && !taken.slice(at, end).some(Boolean)) { taken.fill(true, at, end); mentions.push({ li, at, end, team: n }); }
        from = at + 1;
      }
    }
    const re = /(\$\s*)?([+-]\d+(?:\.\d+)?)/g; let m;          // odds carry a sign: -110, +150
    while ((m = re.exec(line))) {
      const after = line[m.index + m[0].length] || "", before = line[m.index - 1] || "";
      if (m[1] || /[:\/.]/.test(after) || /[:\/]/.test(before)) continue;   // dollar amounts, times, dates
      const v = parseFloat(m[2]);
      if (Number.isInteger(v) && Math.abs(v) >= 100 && Math.abs(v) <= 100000) odds.push({ li, at: m.index, v });
    }
  });
  const legs = [], errors = [], used = new Set();
  for (const o of odds) {
    const near = mentions.filter(t => Math.abs(t.li - o.li) <= 3)
      .map(t => Object.assign({}, t, { d: Math.abs(t.li - o.li) * 1000 + (t.li === o.li ? Math.abs(o.at - t.end) : 500) }))
      .sort((a, b) => a.d - b.d);
    if (!near.length) continue;
    const pick = near[0];
    if (used.has(pick.team)) continue;
    let line = null;                               // spread: a signed small number between the team and the odds
    if (pick.li === o.li) {
      const mid = lines[o.li].slice(Math.min(pick.end, o.at), Math.max(pick.end, o.at));
      const sm = mid.match(/(^|\s)([+-]\d+(\.\d+)?|pk|pick)(?=\s|$)/i);
      if (sm) line = /^p/i.test(sm[2]) ? 0 : parseFloat(sm[2]);
    }
    const type = line != null && Math.abs(line) <= 70 ? "spread" : "moneyline";
    const ctx = lines.slice(Math.max(0, o.li - 3), o.li + 4).join(" ").toLowerCase();
    used.add(pick.team);
    if (type === "moneyline" && /spread/.test(ctx) && !/moneyline|money line/.test(ctx)) {
      errors.push(`Could not read the ${pick.team} leg: it looks like a spread but no spread number was found.`); continue;
    }
    const extra = { notes: ["read from a messy paste"] };
    const opp = near.map(t => t.team).find(t => t !== pick.team);
    if (opp) {
      const g = gameOf(pick.team, opp);
      if (g) { extra.opp = opp; extra.where = g.neutral ? "neutral" : (g.home === pick.team ? "home" : "away"); extra.date = g.date; extra.game = g.name; }
      extra.check = true;
      extra.notes.push(`CHECK ME: ${pick.team} and ${opp} are both near these odds; ${pick.team} was the closer one`);
    }
    legs.push(newLeg(pick.team, type, type === "spread" ? line : null, o.v, extra));
  }
  if (!legs.length && !errors.length) errors.push("Could not find any legs: no team name in the model with American odds near it.");
  return { legs, errors };
}

function parseStrict(text) {
  const clean = cleanPaste(text);
  const blocks = [], errors = [];
  let cur = null;
  const close = () => { if (cur && (cur.team || cur.lines.length)) blocks.push(cur); cur = null; };
  const open = () => (cur = cur || { team: null, toks: [], type: null, typeNum: null, matchup: null, lines: [], kinds: 0 });
  const hasOdds = b => b.toks.some(t => NUM_RE.test(t) && Number.isInteger(parseFloat(t)) && Math.abs(parseFloat(t)) >= 100);
  for (const raw of clean.split(/\r?\n/).filter(l => !/^\s*more info\s*$/i.test(l))) {
    const line = raw.replace(/\s+/g, " ").trim(), k = lineKind(line);
    if (k.kind === "blank") { if (cur && hasOdds(cur)) close(); continue; }   // a blank line before the odds does not split a leg
    if (k.kind === "ignore") continue;
    if (k.kind === "team") {
      if (cur && cur.team) close();
      // a block that so far has only a matchup or type line (DraftKings puts the game first) takes this team as its pick
      open(); cur.team = k.team; cur.toks = k.toks; cur.lines.push(line); cur.kinds++; continue;
    }
    if (k.kind === "other") {
      // a line that looks like a whole leg ("Foo State -3 -110") but names no team we know: its own error
      if (/^[a-z].*\s([+-]?\d+(\.\d+)?|ml)$/i.test(line)) { errors.push(`Could not read "${line}": no team in the model matches that name.`); continue; }
      continue;                       // labels, dates and other slip text are skipped
    }
    open(); cur.lines.push(line); cur.kinds++;
    if (k.kind === "type") { cur.type = k.type; cur.typeNum = k.num; }
    else if (k.kind === "at") { if (cur.matchup || k.venueLike) { if (!cur.venue) cur.venue = k.venue; } else cur.matchup = k; }
    else if (k.kind === "nums") cur.toks = cur.toks.concat(k.toks);
  }
  close();
  const legs = [];
  for (const b of blocks) {
    b.single = b.kinds === 1;
    const r = readBlock(b);
    if (r.error) errors.push(r.error); else legs.push(r.leg);
  }
  return { legs, errors };
}

// ---------- CSV
function csvRows(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; } else if (c === '"') q = false; else cell += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(cell); cell = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(cell); rows.push(row); row = []; cell = ""; }
    else cell += c;
  }
  if (cell !== "" || row.length) { row.push(cell); rows.push(row); }
  return rows.filter(r => r.some(x => x.trim() !== ""));
}
function legsFromCSV(text) {
  const rows = csvRows(text), legs = [], errors = [];
  if (!rows.length) return { legs, errors: ["the file is empty"] };
  const head = rows[0].map(h => h.trim().toLowerCase()), col = n => head.indexOf(n);
  const num = s => (s == null || String(s).trim() === "") ? null : Number(String(s).trim());
  rows.slice(1).forEach((r, i) => {
    const n = i + 2, get = k => col(k) >= 0 ? (r[col(k)] || "").trim() : "";
    if (col("favorite") >= 0) {                 // lines.csv layout: game, date, favorite, spread, moneyline
      const team = resolveTeam(get("favorite"));
      if (!team) return errors.push(`row ${n}: "${get("favorite")}" is not a team in the model`);
      const spread = num(get("spread")), ml = num(get("moneyline"));
      const extra = { notes: [] };
      const parts = get("game").split(" at ");
      if (parts.length === 2) {
        const [away, home] = parts.map(x => resolveTeam(x));
        if (away && home) { extra.opp = team === home ? away : home; extra.where = team === home ? "home" : "away"; }
      }
      if (get("date")) extra.date = get("date");
      if (spread != null && !isNaN(spread)) { extra.notes.push("no spread odds in the file, -110 assumed"); legs.push(newLeg(team, "spread", spread, -110, extra)); }
      else if (ml != null && !isNaN(ml)) legs.push(newLeg(team, "moneyline", null, ml, extra));
      else errors.push(`row ${n}: no spread or moneyline`);
    } else if (col("team") >= 0) {              // team, type, line, odds
      const team = resolveTeam(get("team"));
      if (!team) return errors.push(`row ${n}: "${get("team")}" is not a team in the model`);
      const type = /^m/i.test(get("type")) ? "moneyline" : "spread", line = num(get("line")), odds = num(get("odds"));
      if (odds == null || isNaN(odds) || Math.abs(odds) < 100) return errors.push(`row ${n}: odds "${get("odds")}" are not American odds`);
      if (type === "spread" && (line == null || isNaN(line))) return errors.push(`row ${n}: a spread needs a line`);
      legs.push(newLeg(team, type, line, odds));
    } else errors.push("no team or favorite column in the header row");
  });
  return { legs, errors };
}

// ---------- slip
const SLIP_KEY = "bet-checker-slip-v1", LOG_KEY = "bet-checker-log-v3";
const load = k => { try { return JSON.parse(localStorage.getItem(k)) || []; } catch (e) { return []; } };
const save = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} };
let slip = load(SLIP_KEY);
// A duplicate is the same team, bet type, line and odds (and opponent where both are known), against the slip
// or against an earlier leg in the same batch. Duplicates are skipped and counted, never added.
const legKey = l => [l.sport || "cfb", l.team, l.type, l.type === "spread" ? l.line : "", l.odds].join("|");
const sameLeg = (a, b) => legKey(a) === legKey(b) && (!a.opp || !b.opp || a.opp === b.opp);
function addLegs(legs) {
  const added = [];
  let dups = 0;
  for (const l of legs) { if (slip.some(x => sameLeg(x, l)) || added.some(x => sameLeg(x, l))) dups++; else added.push(l); }
  slip = slip.concat(added); save(SLIP_KEY, slip); renderSlip();
  return { added: added.length, dups };
}
function updateLeg(id, patch) { slip = slip.map(l => l.id === id ? Object.assign({}, l, patch) : l); save(SLIP_KEY, slip); renderSlip(); }

function renderParlay() {
  const ev = slip.map(evaluate).filter(Boolean), el = $("parlay");
  if (!slip.length) { el.innerHTML = `<div class="card"><p class="muted" style="margin:0">No legs yet. Paste your slip, upload a CSV, tap a CFP game below, or add one leg by hand.</p></div>`; return; }
  if (ev.length < slip.length) { el.innerHTML = `<div class="card parlay"><p style="margin:0">${slip.length} legs. Pick an opponent for every leg to see the parlay.</p></div>`; return; }
  const p = ev.reduce((a, e) => a * e.p, 1), imp = ev.reduce((a, e) => a * e.imp, 1);
  const dec = slip.reduce((a, l) => a * decimalOdds(l.odds), 1);
  const cls = verdictFor(p - imp)[1];
  el.innerHTML = `<div class="card parlay">
    <div class="muted">${slip.length === 1 ? "1 Leg" : slip.length + "-Leg Parlay"}</div>
    <div class="pgrid">
      <div><div class="muted lbl">$1 Pays (Total)</div><div class="pay${payClass(money(dec))}">${money(dec)}</div></div>
      <div><div class="muted lbl">$5 Pays (Total)</div><div class="pay${payClass(money(5 * dec))}">${money(5 * dec)}</div></div>
      <div><div class="muted lbl">Model Hit Chance</div><div class="big${payClass(pctTiny(p))}">${pctTiny(p)}</div></div>
      <div><div class="muted lbl">Books' Implied Chance</div><div class="big${payClass(pctTiny(imp))}">${pctTiny(imp)}</div></div>
    </div>
    ${bars(p, imp, cls).replace(`>${pct(p)}<`, `>${barPct(p)}<`).replace(`>${pct(imp)}<`, `>${barPct(imp)}<`)}
    ${slip.length > 10 ? `<p class="toomany">${slip.length} legs is not a realistic parlay. The combined chance is effectively zero and the payout is arithmetic, not an expectation.</p>` : ""}
    <div class="muted">Legs multiplied together as if independent. That overstates the chance when legs are in the same game. Payout is from the odds you entered, stake included.</div>
  </div>`;
}

function legCard(l) {
  const e = evaluate(l), where = { home: "at home", away: "away", neutral: "neutral site" }[l.where];
  const top = `<div class="legtop"><div class="legid"><span class="abbr">${esc(abbr(l.team))}</span><div><div class="legname">${esc(legText(l))} <span class="odds num">${esc(oddsText(l.odds))}</span></div>
      <div class="muted">${l.opp ? `vs ${esc(l.opp)}, ${where}` : "opponent not picked yet"}${l.date ? ", " + esc(l.date) : ""}${l.game ? ", " + esc(l.game) : ""}</div></div></div>
      <div style="text-align:right">${e ? `<span class="chip ${e.cls}">${e.verdict}</span>` : ""}${l.check ? `<div><span class="chip check" title="Pick guessed from a messy paste">CHECK ME</span></div>` : ""}</div></div>`;
  const nums = e ? `<div class="nums">
      <div class="stat"><span class="muted">Model ${l.type === "spread" ? "Cover" : "Win"}</span><b>${pct(e.p)}</b></div>
      <div class="stat"><span class="muted">Book Implied</span><b>${pct(e.imp)}</b></div>
      <div class="stat"><span class="muted">Edge, Pct Pts</span><b class="${e.edge >= 0.03 ? "up" : e.edge <= -0.03 ? "down" : ""}">${sgn((100 * e.edge).toFixed(1))}</b></div></div>
    ${bars(e.p, e.imp, e.cls)}
    <div class="fine">Predicted margin ${esc(l.team)} ${sgn(e.m.toFixed(1))} points, plausible range ${sgn(e.lo.toFixed(0))} to ${sgn(e.hi.toFixed(0))} (plus or minus one residual SD, ${e.sd.toFixed(1)}). Win chance ${pct(e.win)}. Break-even at ${esc(oddsText(l.odds))}: ${pct(e.imp)}${l.odds === -110 ? "" : " (at -110 it is 52.4%)"}.</div>
    ${e.filled.length ? `<div class="fine">Not known for this matchup, training average used: ${e.filled.join(", ")}.</div>` : ""}` :
    `<div class="rowctl" style="display:block"><label>Opponent for ${esc(l.team)}</label><input data-opp="${l.id}" autocomplete="off" placeholder="Type a few letters"><div class="picklist" data-opplist="${l.id}"></div></div>`;
  const notes = l.notes && l.notes.length ? `<div class="muted">${l.notes.map(esc).join("; ")}</div>` : "";
  const ctl = `<div class="rowctl">
      <div class="seg"><button data-type="spread" data-id="${l.id}" class="${l.type === "spread" ? "on" : ""}">Spread</button><button data-type="moneyline" data-id="${l.id}" class="${l.type === "moneyline" ? "on" : ""}">ML</button></div>
      <span class="${l.type === "spread" ? "" : "hidden"}" data-linebox="${l.id}"><label>${esc(l.team)} Line</label><input type="number" step="0.5" inputmode="decimal" data-line="${l.id}" value="${l.line == null ? "" : l.line}"></span>
      <span><label>Odds</label><input type="number" step="1" inputmode="numeric" data-odds="${l.id}" value="${l.odds}"></span>
    </div>
    <details><summary>More: Venue, Log, Remove</summary>
      <div class="rowctl"><label>Where ${esc(l.team)} Plays</label>
        <select data-where="${l.id}" style="width:auto">${["home", "away", "neutral"].map(w => `<option value="${w}"${w === l.where ? " selected" : ""}>${{ home: "Home", away: "Away", neutral: "Neutral site" }[w]}</option>`).join("")}</select></div>
      <div class="rowctl"><button class="small ghost" data-log="${l.id}" ${e ? "" : "disabled"}>Save to Bet Log</button><button class="small danger" data-remove="${l.id}">Remove Leg</button></div>
    </details>`;
  return `<div class="legrow ${e ? e.cls : ""}" data-leg="${l.id}">${top}${nums}${notes}${ctl}</div>`;
}

function renderSlip() {
  renderParlay();
  const ready = slip.length && slip.every(l => evaluate(l));
  const dec = slip.reduce((a, l) => a * decimalOdds(l.odds), 1);
  $("slip").innerHTML = slip.length ? `<div class="card slipcard"><div class="leglist">${slip.map(legCard).join("")}</div>
    <div class="payrow"><span>${slip.length === 1 ? "Single" : slip.length + "-Leg Parlay"}, $1 Pays</span><span class="pay">${ready ? money(dec) : "pick opponents"}</span></div>
    <div class="slipactions"><button class="ghost small" id="logall">Save All Legs to the Bet Log</button></div></div>` : "";
  const lone = id => slip.find(l => l.id === id);
  $("slip").querySelectorAll("[data-type]").forEach(b => b.onclick = () => {
    const l = lone(b.dataset.id), t = b.dataset.type;
    updateLeg(l.id, { type: t, line: t === "spread" ? (l.line == null ? 0 : l.line) : null });
  });
  $("slip").querySelectorAll("[data-line]").forEach(i => i.onchange = () => { const v = parseFloat(i.value); if (isFinite(v)) updateLeg(i.dataset.line, { line: v }); });
  $("slip").querySelectorAll("[data-odds]").forEach(i => i.onchange = () => { const v = parseFloat(i.value); if (isFinite(v) && Math.abs(v) >= 100) updateLeg(i.dataset.odds, { odds: v }); });
  $("slip").querySelectorAll("[data-where]").forEach(s => s.onchange = () => updateLeg(s.dataset.where, { where: s.value }));
  $("slip").querySelectorAll("[data-remove]").forEach(b => b.onclick = () => { slip = slip.filter(l => l.id !== b.dataset.remove); save(SLIP_KEY, slip); renderSlip(); });
  $("slip").querySelectorAll("[data-log]").forEach(b => b.onclick = () => { logLegs([lone(b.dataset.log)]); b.textContent = "Saved"; });
  $("slip").querySelectorAll("[data-opp]").forEach(i => picker(i, $("slip").querySelector(`[data-opplist="${i.dataset.opp}"]`),
    n => updateLeg(i.dataset.opp, { opp: n }), n => n !== lone(i.dataset.opp).team));
  if ($("logall")) $("logall").onclick = () => { logLegs(slip.filter(l => evaluate(l))); $("logall").textContent = "Saved"; };
}

// ---------- searchable team picker
function picker(input, list, onPick, allow) {
  const show = () => {
    const q = input.value.trim().toLowerCase();
    if (!q) { list.innerHTML = ""; return; }
    const hits = SD(sport).names.filter(n => (!allow || allow(n)) && n.toLowerCase().includes(q))
      .sort((a, b) => a.toLowerCase().indexOf(q) - b.toLowerCase().indexOf(q) || a.localeCompare(b)).slice(0, 8);
    list.innerHTML = hits.length ? hits.map(n => `<button class="ghost" data-n="${esc(n)}">${esc(n)}</button>`).join("") : `<span class="muted">No team matches "${esc(input.value)}".</span>`;
    list.querySelectorAll("button").forEach(b => b.onclick = () => { input.value = b.dataset.n; list.innerHTML = ""; onPick(b.dataset.n); });
  };
  input.addEventListener("input", show);
}

// ---------- Undo bar: destructive one-tap actions can be taken back for 10 seconds (not after a reload)
let undoTimer = null;
function offerUndo(text, restore) {
  clearTimeout(undoTimer);
  $("undotext").textContent = text + " ";
  $("undo").classList.remove("hidden");
  $("undobtn").onclick = () => { clearTimeout(undoTimer); $("undo").classList.add("hidden"); restore(); };
  undoTimer = setTimeout(() => $("undo").classList.add("hidden"), 10000);
}
// Refresh: re-read the saved slip and log and redraw everything, as a manual backup for the automatic redraws
function refreshAll() {
  slip = load(SLIP_KEY); renderSlip(); renderLog();
  const b = $("refresh"); b.textContent = "Refreshed"; setTimeout(() => (b.textContent = "Refresh"), 1200);
}

// ---------- two-tap confirmation (no pop-up dialogs)
function armed(btn, label, action) {
  let timer = null;
  btn.onclick = () => {
    if (btn.classList.contains("armed")) { clearTimeout(timer); btn.classList.remove("armed"); btn.textContent = label; action(); return; }
    btn.classList.add("armed"); btn.textContent = "Tap Again to Confirm";
    timer = setTimeout(() => { btn.classList.remove("armed"); btn.textContent = label; }, 4000);
  };
}

// ---------- bet log
function logLegs(legs) {
  const log = load(LOG_KEY);
  for (const l of legs) {
    const e = evaluate(l);
    if (!e) continue;
    log.push({ when: new Date().toLocaleString(), date: l.date || "", leg: `${legText(l)} (${oddsText(l.odds)}) vs ${l.opp}`,
               modelP: e.p, imp: e.imp, edge: e.edge, verdict: e.verdict.toLowerCase(), result: "pending" });
  }
  save(LOG_KEY, log); renderLog();
}
function renderLog() {
  const l = load(LOG_KEY);
  $("log").innerHTML = l.map((r, i) => `<tr><td>${esc(r.date || "")}</td><td>${esc(r.leg)}</td><td>${pct(r.modelP)}</td><td>${pct(r.imp)}</td>
    <td>${r.edge == null ? "" : sgn((100 * r.edge).toFixed(1)) + " pct pts"}</td><td>${esc(r.verdict)}</td>
    <td><select data-i="${i}" style="min-height:36px;width:auto">${["pending", "win", "loss", "push"].map(o => `<option${o === r.result ? " selected" : ""}>${o}</option>`).join("")}</select></td></tr>`).join("");
  const n = k => l.filter(r => r.result === k).length;
  $("tally").textContent = `${l.length} ${l.length === 1 ? "leg" : "legs"} logged: ${n("win")} won, ${n("loss")} lost, ${n("push")} pushed, ${n("pending")} pending.`;
  $("log").querySelectorAll("select").forEach(s => s.onchange = () => { const x = load(LOG_KEY); x[s.dataset.i].result = s.value; save(LOG_KEY, x); renderLog(); });
}

// ---------- add forms
function setTab(t) {
  document.querySelectorAll("[data-panel]").forEach(p => p.classList.toggle("hidden", p.dataset.panel !== t));
  document.querySelectorAll("[data-tab]").forEach(b => b.classList.toggle("ghost", b.dataset.tab !== t));
}
function messages(el, added, errors, dups) {
  const a = `Added ${added} ${added === 1 ? "leg" : "legs"}`, d = dups ? `, ${dups} ${dups === 1 ? "duplicate" : "duplicates"} skipped (already on the slip)` : "";
  el.innerHTML = (added || dups ? `<p class="muted">${a}${d}.</p>` : "") +
    (errors.length ? `<p class="warn">${errors.map(esc).join("<br>")}</p>` : "");
}
function pasteSlip(text, replace) {
  const { legs, errors } = parseSlip(text);
  if (replace == null) replace = $("replaceslip").checked;
  const prior = slip.slice();
  if (!legs.length && !errors.length) { $("pastemsg").innerHTML = `<p class="warn">Nothing to read: paste a slip first.</p>`; return { legs, errors, prior: prior.length }; }
  if (replace && legs.length) { slip = []; save(SLIP_KEY, slip); }
  const { added, dups } = addLegs(legs);
  messages($("pastemsg"), added, errors, dups);
  // always say what was already on the slip before this paste
  const list = prior.slice(0, 4).map(l => legText(l) + " " + oddsText(l.odds)).join(", ") + (prior.length > 4 ? ", ..." : "");
  const n = prior.length, legsWord = n === 1 ? "1 leg" : n + " legs";
  const note = !n ? "Your slip was empty before this paste." :
    replace && legs.length ? `Replaced the ${legsWord} that ${n === 1 ? "was" : "were"} on the slip (${list}).` :
    !added ? `Your slip already had ${legsWord} (${list}).` :
    `Your slip already had ${legsWord} (${list}); the new legs were added after ${n === 1 ? "it" : "them"}. Turn on Replace Slip to start fresh.`;
  $("pastemsg").insertAdjacentHTML("afterbegin", `<p class="muted">${esc(note)}</p>`);
  return { legs, errors, prior: n, added, dups };
}
function loadCSV(text) {
  const { legs, errors } = legsFromCSV(text);
  const { added, dups } = addLegs(legs);
  messages($("filemsg"), added, errors.map(e => "Not added: " + e + "."), dups);
  if (legs.length) $("filemsg").innerHTML += `<p class="muted">From the file: ${legs.map(l => esc(legText(l) + " " + oddsText(l.odds))).join(", ")}.</p>`;
  return { legs, errors, added, dups };
}
const hand = { team: null, opp: null, type: "spread" };
function handRefresh() {
  $("handlinebox").classList.toggle("hidden", hand.type !== "spread");
  $("handlinelabel").textContent = hand.team ? `${hand.team} Line (Their Spread, -4.5 If Favored)` : "Line (Spread for Your Team)";
  document.querySelectorAll("#handtype button").forEach(b => b.classList.toggle("on", b.dataset.v === hand.type));
}

function demoLeg(g, sp = "cfb") {
  const team = g.team === "home" ? g.home : g.away, opp = g.team === "home" ? g.away : g.home;
  const game = SD(sp).games.find(x => (x.home === g.home && x.away === g.away));
  return newLeg(team, g.type, g.type === "spread" ? g.line : null, g.odds,
    { sport: sp, opp, where: g.neutral ? "neutral" : g.team, date: game ? game.date : g.label.slice(-11, -1), game: game ? game.name : "" });
}
function renderDemos() {
  demoRow("demos", DEMO, "cfb");
  if (NFL && NFL.demo.length) { $("nfldemohead").classList.remove("hidden"); demoRow("nfldemos", NFL.demo, "nfl"); }
}
function demoRow(id, list, sp) {
  $(id).innerHTML = list.map((g, i) => {
    const l = demoLeg(g, sp), e = evaluate(l);
    return `<button class="demo" data-i="${i}"><div><b>${esc(legText(l))} ${esc(oddsText(l.odds))}</b></div>
      <div class="muted">${esc(g.away)} at ${esc(g.home)}, ${esc(l.date)}</div>
      <div class="muted">Model ${pct(e.p)} vs book ${pct(e.imp)}</div><span class="chip ${e.cls}">${e.verdict}</span></button>`;
  }).join("");
  $(id).querySelectorAll("button").forEach(b => b.onclick = () => {
    if (!addLegs([demoLeg(list[b.dataset.i], sp)]).dups) return;
    const old = b.querySelector(".already"); if (old) old.remove();
    b.insertAdjacentHTML("beforeend", `<div class="muted already">Already on your slip.</div>`);
    setTimeout(() => { const x = b.querySelector(".already"); if (x) x.remove(); }, 2500);
  });
}

// Sports Matthew bets. A sport is enabled when its model and team table are embedded (SPORTDATA); the header builds
// itself from this list. College Football and NFL have models; nothing is invented for the others.
const SPORTS = [
  { key: "cfb", name: "College Football", enabled: true, model: "cfb-v3" },
  { key: "nfl", name: "NFL", enabled: !!NFL, model: NFL ? "nfl-v1" : null },
  { key: "nba", name: "NBA", enabled: false, model: null },
  { key: "cbb", name: "College Basketball", enabled: false, model: null },
];
let sport = "cfb";
function initSports() {
  const sel = $("sport");
  // The other sports are shown as disabled ("Soon") but stay selectable, so picking one can show the note below;
  // the selection then goes straight back to the live sport and nothing else changes.
  sel.innerHTML = SPORTS.map(x => `<option value="${x.key}"${x.enabled ? "" : ' class="soon" aria-disabled="true"'}${x.key === sport ? " selected" : ""}>${esc(x.name)}${x.enabled ? "" : " (Soon)"}</option>`).join("");
  sel.onchange = () => {
    const pick = SPORTS.find(x => x.key === sel.value);
    if (pick && pick.enabled) {
      sport = pick.key;
      $("sportnote").textContent = sport === "cfb" ? "" : `${pick.name} selected: paste, CSV and Add One Leg now read ${pick.name} teams. Legs already on the slip keep their own sport.`;
      $("sportnote").classList.toggle("hidden", sport === "cfb");
      $("teamq").value = ""; $("teamlist").innerHTML = ""; $("teaminfo").textContent = ""; hand.team = null; hand.opp = null; handRefresh();
      return;
    }
    const live = SPORTS.filter(x => x.enabled).map(x => x.name), next = SPORTS.find(x => !x.enabled);
    const liveText = live.length > 1 ? live.slice(0, -1).join(", ") + " and " + live[live.length - 1] + " are" : live[0] + " is";
    $("sportnote").textContent = `No model yet. ${liveText} live${next ? ", " + next.name + " is next" : ""}.`;
    $("sportnote").classList.remove("hidden");
    sel.value = sport;
  };
}
function showView(v) {
  document.querySelectorAll("[data-viewpanel]").forEach(p => p.classList.toggle("hidden", p.dataset.viewpanel !== v));
  document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("on", b.dataset.view === v));
  window.scrollTo(0, 0);
}
const THEME_KEY = "bet-checker-theme";
function applyTheme(t) {
  document.body.classList.toggle("light", t === "light");
  const next = t === "light" ? "Dark" : "Light";
  $("themebtn").innerHTML = `<span class="long">${next} Mode</span><span class="short">${next}</span>`;
}
function init() {
  let theme = "dark";
  try { theme = localStorage.getItem(THEME_KEY) === "light" ? "light" : "dark"; } catch (e) {}
  applyTheme(theme);
  $("themebtn").onclick = () => {
    theme = theme === "light" ? "dark" : "light"; applyTheme(theme);
    try { localStorage.setItem(THEME_KEY, theme); } catch (e) {}
  };
  const fact = (k, v) => `<div class="stat"><span class="muted">${k}</span><b>${v}</b></div>`;
  $("facts").innerHTML = fact("Adjusted R-Squared", MODEL.adj_r2.toFixed(3)) + fact("Test MAE", MODEL.test_mae.toFixed(2) + " pts") +
    fact("Residual SD", MODEL.sd.toFixed(1) + " pts") + fact("Ratings Through", MODEL.last_game.slice(0, 10)) +
    fact("FBS Teams", NAMES.length) + fact("Features", Object.keys(MODEL.coef).length);
  if (NFL) {
    const N = NFL.model;
    $("nflfacts").innerHTML = fact("Adjusted R-Squared", N.adj_r2.toFixed(3)) + fact("Test MAE", N.test_mae.toFixed(2) + " pts") +
      fact("Residual SD", N.sd.toFixed(1) + " pts") + fact("Ratings Through", N.last_game.slice(0, 10)) +
      fact("NFL Teams", NFL_NAMES.length) + fact("Features", Object.keys(N.coef).length);
    $("nflsub").textContent = `NFL v1 ridge model, trained on ${N.n_train} games (2022-2023), tested on 2024 to date. Elo home advantage ${N.hfa.toFixed(0)} Elo points. Gradient boosting scored ${N.hgb_test_mae.toFixed(2)} test MAE; the page uses ridge.`;
    $("nflcard").classList.remove("hidden");
  }
  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => showView(b.dataset.view));
  initSports();
  $("newslip").onclick = () => {                  // one tap clears; Undo for 10 seconds (until reload) puts the legs back
    const was = slip.slice();
    slip = []; save(SLIP_KEY, slip); renderSlip(); $("pastebox").value = ""; $("pastemsg").innerHTML = ""; showView("slip");
    if (was.length) offerUndo(`Slip cleared (${was.length} ${was.length === 1 ? "leg" : "legs"}).`, () => { slip = was; save(SLIP_KEY, slip); renderSlip(); showView("slip"); });
  };
  $("refresh").onclick = refreshAll;
  $("sub").textContent = `v3 ridge model: adjusted R-squared ${MODEL.adj_r2.toFixed(3)}, test MAE ${MODEL.test_mae.toFixed(2)} points, residual SD ${MODEL.sd.toFixed(1)} points. Team ratings use games through ${MODEL.last_game.slice(0, 10)}. ${NAMES.length} FBS teams.`;
  document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => setTab(b.dataset.tab));
  setTab("paste");
  $("pasteadd").onclick = () => pasteSlip($("pastebox").value);
  $("csvfile").onchange = () => { const f = $("csvfile").files[0]; if (!f) return; const r = new FileReader(); r.onload = () => loadCSV(String(r.result)); r.readAsText(f); };
  picker($("teamq"), $("teamlist"), n => {
    hand.team = n; const g = findGame(n);
    hand.opp = g ? (g.home === n ? g.away : g.home) : null;
    $("teaminfo").textContent = g ? `Next game: ${g.away} at ${g.home}, ${g.date}${g.neutral ? " (neutral site)" : ""}.` : "";
    $("oppbox").classList.toggle("hidden", !!g); handRefresh();
  });
  picker($("oppq"), $("opplist"), n => { hand.opp = n; }, n => n !== hand.team);
  document.querySelectorAll("#handtype button").forEach(b => b.onclick = () => { hand.type = b.dataset.v; handRefresh(); });
  $("handadd").onclick = () => {
    const odds = parseFloat($("handodds").value), line = parseFloat($("handline").value);
    if (!hand.team) return $("handmsg").textContent = "Pick a team first.";
    if (!hand.opp) return $("handmsg").textContent = "Pick the opponent.";
    if (!isFinite(odds) || Math.abs(odds) < 100) return $("handmsg").textContent = "Enter American odds, for example -110.";
    if (hand.type === "spread" && !isFinite(line)) return $("handmsg").textContent = `Enter ${hand.team}'s line.`;
    $("handmsg").textContent = "";
    const g = findGame(hand.team);
    const extra = g ? {} : { opp: hand.opp, where: "home" };
    if (addLegs([newLeg(hand.team, hand.type, hand.type === "spread" ? line : null, odds, extra)]).dups) $("handmsg").textContent = "Already on your slip: 1 duplicate skipped.";
  };
  handRefresh();
  $("clear").onclick = () => {
    const was = load(LOG_KEY);
    save(LOG_KEY, []); renderLog();
    if (was.length) offerUndo(`Bet log cleared (${was.length} ${was.length === 1 ? "entry" : "entries"}).`, () => { save(LOG_KEY, was); renderLog(); });
  };
  renderDemos(); renderSlip(); renderLog();
}
init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
