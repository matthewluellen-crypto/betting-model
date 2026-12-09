"""College football data loader (ESPN public scoreboard API, no key).

One loader per sport: this file is the CFB loader. An NFL loader would live
in src/load_nfl.py and return a DataFrame with the same columns.

The ESPN payload also contains an "odds" field. This code never reads it:
v1 takes the market line only from the hand-filled lines.csv.
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
URL = ("https://site.api.espn.com/apis/site/v2/sports/football/college-football/"
       "scoreboard?dates={season}&seasontype={stype}&week={week}&groups=80&limit=300")

SEASONS = [2023, 2024, 2025, 2026]
WARMUP_SEASONS = [2021, 2022]  # v2: rating warm-up only, never trained or tested on
CURRENT_SEASON = 2026  # always re-download this season's files (games still being played)


def _fetch(season, stype, week, refresh=False):
    path = RAW / f"cfb_{season}_type{stype}_week{week:02d}.json"
    if path.exists() and not (refresh and season == CURRENT_SEASON):
        return json.loads(path.read_text())
    req = urllib.request.Request(URL.format(season=season, stype=stype, week=week),
                                 headers={"User-Agent": "betting-model-v1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    if len(data.get("events", [])) >= 300:
        raise RuntimeError(f"{path.name}: hit the 300-event page limit, data may be truncated")
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    time.sleep(0.2)
    return data


def download(refresh=False, seasons=None):
    """Download regular season (weeks 1-17) and postseason (weeks 1-6) for each season."""
    for season in seasons or SEASONS:
        for week in range(1, 18):
            _fetch(season, 2, week, refresh)
        for week in range(1, 7):
            _fetch(season, 3, week, refresh)


def _parse_event(e):
    c = e["competitions"][0]
    home = next(x for x in c["competitors"] if x["homeAway"] == "home")
    away = next(x for x in c["competitors"] if x["homeAway"] == "away")
    venue = c.get("venue", {})
    addr = venue.get("address", {})
    status = c["status"]["type"]
    notes = "; ".join(n.get("headline", "") for n in c.get("notes", []))
    final = status.get("completed", False)
    return {
        "game_id": e["id"],
        "season": e["season"]["year"],
        "season_type": e["season"]["type"],
        "kickoff_utc": pd.Timestamp(c["date"]),
        "name": e["name"],
        "notes": notes,
        "status": status.get("name"),
        "completed": final,
        "neutral_site": int(bool(c.get("neutralSite", False))),
        "venue_id": venue.get("id"),
        "venue": venue.get("fullName"),
        "venue_city": addr.get("city"),
        "venue_state": addr.get("state"),
        "venue_country": addr.get("country"),
        "indoor": int(bool(venue.get("indoor", False))),
        "home_id": home["team"]["id"],
        "home": home["team"].get("location") or home["team"].get("displayName"),
        "away_id": away["team"]["id"],
        "away": away["team"].get("location") or away["team"].get("displayName"),
        "home_pts": float(home["score"]) if final else None,
        "away_pts": float(away["score"]) if final else None,
    }


def load_cfb(download_first=True, refresh=False, seasons=None):
    """Return one row per game across the given seasons (default SEASONS, as in v1), sorted by kickoff.

    For neutral-site games ESPN still lists one team as "home"; that is the
    designated home team, and margin = designated home pts minus away pts.
    v2 passes seasons=WARMUP_SEASONS + SEASONS to warm its ratings up; v1 never sees 2021-2022.
    """
    seasons = list(seasons or SEASONS)
    if download_first:
        download(refresh=refresh, seasons=seasons)
    rows = []
    for path in sorted(RAW.glob("cfb_*.json")):
        if int(path.name.split("_")[1]) not in seasons:
            continue
        week = int(path.stem.split("week")[1])          # ESPN week of the file, used by v2's weekly ratings
        for e in json.loads(path.read_text()).get("events", []):
            rows.append({**_parse_event(e), "week": week})
    df = pd.DataFrame(rows).drop_duplicates("game_id")
    df = df[df["status"] != "STATUS_CANCELED"]
    df["margin"] = df["home_pts"] - df["away_pts"]
    return df.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


if __name__ == "__main__":
    g = load_cfb(refresh=True)
    print(g.groupby(["season", "season_type", "completed"]).size())
