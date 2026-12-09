"""NFL data from nflverse (free, open): schedules with results, rest days, roof and closing lines, plus play-by-play.

Files are downloaded once and cached under data/nfl/; a cached file is never downloaded again (pass refresh=True to
re-download the schedule, which is the only file that changes during a season).

  data/nfl/games.csv                       nflverse schedules release (all seasons, one file)
  data/nfl/pbp/play_by_play_<season>.parquet nflverse play-by-play release, one file per season
  data/nfl/stadiums.csv                    stadium city/state/country (typed in) and coordinates (geocoded)
  data/nfl/weather/                        Open-Meteo kickoff-hour weather, same code and format as college

Stadium coordinates are not typed in from memory: as for college, each stadium's city is geocoded with the
Open-Meteo geocoding API and accepted only when the place is in the right state or country. The city, state and
country of each nflverse stadium_id are typed in below (stadium_id is nflverse's own code).
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NFL = ROOT / "data" / "nfl"
GAMES_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]       # 2021 is rating warm-up only
UA = {"User-Agent": "betting-model-v1"}

# nflverse stadium_id -> (city, state or "", country code). Stadium names that moved city under one id are
# handled by STADIUM_NAME_OVERRIDE (nflverse files a 2026 London game under JAX00).
STADIUM_CITY = {
    "ATL97": ("Atlanta", "GA", "US"), "BAL00": ("Baltimore", "MD", "US"), "BOS00": ("Foxborough", "MA", "US"),
    "BUF00": ("Orchard Park", "NY", "US"), "CAR00": ("Charlotte", "NC", "US"), "CHI98": ("Chicago", "IL", "US"),
    "CIN00": ("Cincinnati", "OH", "US"), "CLE00": ("Cleveland", "OH", "US"), "DAL00": ("Arlington", "TX", "US"),
    "DEN00": ("Denver", "CO", "US"), "DET00": ("Detroit", "MI", "US"), "FRA00": ("Frankfurt am Main", "", "DE"),
    "GER00": ("Munich", "", "DE"), "GNB00": ("Green Bay", "WI", "US"), "HOU00": ("Houston", "TX", "US"),
    "IND00": ("Indianapolis", "IN", "US"), "JAX00": ("Jacksonville", "FL", "US"), "KAN00": ("Kansas City", "MO", "US"),
    "LAX01": ("Inglewood", "CA", "US"), "LON00": ("London", "", "GB"), "LON02": ("London", "", "GB"),
    "MAD01": ("Madrid", "", "ES"), "MEL00": ("Melbourne", "", "AU"), "MEX00": ("Mexico City", "", "MX"),
    "MIA00": ("Miami Gardens", "FL", "US"), "MIN01": ("Minneapolis", "MN", "US"), "MUN01": ("Munich", "", "DE"),
    "NAS00": ("Nashville", "TN", "US"), "NOR00": ("New Orleans", "LA", "US"), "NYC01": ("East Rutherford", "NJ", "US"),
    "PAR00": ("Saint-Denis", "", "FR"), "PHI00": ("Philadelphia", "PA", "US"), "PHO00": ("Glendale", "AZ", "US"),
    "PIT00": ("Pittsburgh", "PA", "US"), "RIO00": ("Rio de Janeiro", "", "BR"), "SAO00": ("Sao Paulo", "", "BR"),
    "SEA00": ("Seattle", "WA", "US"), "SFO01": ("Santa Clara", "CA", "US"), "TAM00": ("Tampa", "FL", "US"),
    "VEG00": ("Las Vegas", "NV", "US"), "WAS00": ("Landover", "MD", "US"),
}
STADIUM_NAME_OVERRIDE = {"Tottenham Hotspur Stadium": ("LON02", "London", "", "GB")}
STADIUM_CITY.update({"DUB00": ("Dublin", "", "IE"), "BER00": ("Berlin", "", "DE")})

# nflverse files every 2025 international game under the home team's US stadium (stadium_id, name and roof), so the
# real venue is typed in here by game_id: (stadium_id, stadium name, roof or None when not known). With roof None a
# retractable roof falls back to the stadium's usual state in the data, as for future games.
GAME_VENUE_OVERRIDE = {
    "2025_01_KC_LAC": ("SAO00", "Arena Corinthians", "outdoors"),
    "2025_04_MIN_PIT": ("DUB00", "Croke Park", "outdoors"),
    "2025_05_MIN_CLE": ("LON02", "Tottenham Hotspur Stadium", "outdoors"),
    "2025_06_DEN_NYJ": ("LON02", "Tottenham Hotspur Stadium", "outdoors"),
    "2025_07_LA_JAX": ("LON00", "Wembley Stadium", "outdoors"),
    "2025_10_ATL_IND": ("BER00", "Olympiastadion Berlin", "outdoors"),
    "2025_11_WAS_MIA": ("MAD01", "Bernabeu", None),
}
# nflverse lists these open-air stadiums (roof over the stands only, field open) as "dome" for their 2026 games.
ROOF_OVERRIDE = {"MEL00": "outdoors", "PAR00": "outdoors", "MUN01": "outdoors"}
STATE_NAMES = {"GA": "Georgia", "MD": "Maryland", "MA": "Massachusetts", "NY": "New York", "NC": "North Carolina",
               "IL": "Illinois", "OH": "Ohio", "TX": "Texas", "CO": "Colorado", "MI": "Michigan", "WI": "Wisconsin",
               "IN": "Indiana", "MO": "Missouri", "CA": "California", "FL": "Florida", "MN": "Minnesota",
               "TN": "Tennessee", "LA": "Louisiana", "NJ": "New Jersey", "PA": "Pennsylvania", "AZ": "Arizona",
               "WA": "Washington", "NV": "Nevada"}

TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens", "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers", "CHI": "Chicago Bears", "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys", "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars", "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers", "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings", "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers", "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers", "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}


def _download(url, path, refresh=False):
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r:
        data = r.read()
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(path)
    print(f"downloaded {path.relative_to(ROOT)} ({len(data):,} bytes)")
    return path


def schedules(refresh=False):
    return pd.read_csv(_download(GAMES_URL, NFL / "games.csv", refresh), low_memory=False)


def pbp(season):
    path = _download(PBP_URL.format(season=season), NFL / "pbp" / f"play_by_play_{season}.parquet")
    cols = ["game_id", "season", "posteam", "defteam", "play_type", "pass", "rush", "epa", "success"]
    return pd.read_parquet(path, columns=cols)


def _geocode(city, state, country):
    q = urllib.parse.urlencode({"name": city, "count": 20, "language": "en", "format": "json", "countryCode": country})
    req = urllib.request.Request(f"https://geocoding-api.open-meteo.com/v1/search?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.loads(r.read()).get("results", [])
    time.sleep(0.15)
    want = STATE_NAMES.get(state) if state else None
    for hit in res:
        if want is None or hit.get("admin1") == want:
            return hit["latitude"], hit["longitude"], f"{hit['name']}, {hit.get('admin1', '')}, {country}"
    return None


def stadiums(g):
    """One row per stadium key used in g: city/state/country, coordinates (geocoded), dome and retractable flags."""
    path = NFL / "stadiums.csv"
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["stadium_key"])
    roofs = g.groupby("stadium_key").roof.agg(lambda x: set(x.dropna().astype(str)))
    rows = []
    for key, rs in roofs.items():
        old = have[have.stadium_key == key]
        city, state, country = g.loc[g.stadium_key == key, ["city", "state", "country"]].iloc[0]
        if len(old) and pd.notna(old.lat.iloc[0]):
            lat, lon, src = old.lat.iloc[0], old.lon.iloc[0], old.source.iloc[0]
        else:
            hit = _geocode(city, state, country)
            lat, lon, src = (hit if hit else (np.nan, np.nan, "geocoder found no match"))
            src = f"Open-Meteo geocoding: {src}" if hit else src
        rows.append({"stadium_key": key, "stadium": g.loc[g.stadium_key == key, "stadium"].iloc[-1], "city": city,
                     "state": state, "country": country, "lat": lat, "lon": lon, "source": src,
                     "dome": int(rs <= {"dome"} and "dome" in rs),
                     "retractable": int(bool(rs & {"open", "closed"})), "roof_values": ",".join(sorted(rs))})
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def game_table(refresh=False):
    """Every 2021+ game except Super Bowls: the same columns as the college game table, plus nflverse's lines."""
    s = schedules(refresh)
    s = s[s.season.isin(SEASONS) & (s.game_type != "SB")].copy()
    for gid, (sid, name, roof) in GAME_VENUE_OVERRIDE.items():
        s.loc[s.game_id == gid, ["stadium_id", "stadium", "roof"]] = [sid, name, roof]
    for sid, roof in ROOF_OVERRIDE.items():
        s.loc[s.stadium_id == sid, "roof"] = roof
    et = pd.to_datetime(s.gameday + " " + s.gametime.fillna("13:00"))
    s["kickoff_utc"] = et.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").dt.tz_convert("UTC")
    s["completed"] = s.result.notna()
    s["home"], s["away"] = s.home_team, s.away_team
    s["home_pts"], s["away_pts"] = s.home_score, s.away_score
    s["margin"] = s.home_score - s.away_score
    s["neutral_site"] = (s.location == "Neutral").astype(int)
    s["season_type"] = np.where(s.game_type == "REG", 2, 3)
    # stadium key and location
    keys, cities, states, countries = [], [], [], []
    for r in s.itertuples():
        if r.stadium in STADIUM_NAME_OVERRIDE and r.stadium_id != STADIUM_NAME_OVERRIDE[r.stadium][0]:
            k, c, st, co = STADIUM_NAME_OVERRIDE[r.stadium]
        else:
            k = r.stadium_id
            c, st, co = STADIUM_CITY.get(k, (None, None, None))
        keys.append(k); cities.append(c); states.append(st); countries.append(co)
    s["stadium_key"], s["city"], s["state"], s["country"] = keys, cities, states, countries
    missing = s[s.city.isna()].stadium_id.unique()
    if len(missing):
        raise SystemExit(f"no city typed in for nflverse stadium_id(s): {list(missing)}")
    st = stadiums(s)
    s = s.merge(st[["stadium_key", "lat", "lon", "dome", "retractable"]], on="stadium_key", how="left")
    # indoor: dome, or a retractable roof reported closed. A retractable roof with no report (future games) uses
    # the stadium's most common state in the data.
    usual_closed = s[s.retractable == 1].groupby("stadium_key").roof.agg(
        lambda x: (x.dropna() == "closed").mean() > 0.5 if x.notna().any() else False)
    s["indoor"] = np.where(s.roof.isin(["dome", "closed"]), 1,
                  np.where(s.roof.isin(["outdoors", "open"]), 0,
                           s.stadium_key.map(usual_closed).astype("boolean").fillna(False).astype(int) | s.dome))
    s = s.rename(columns={"home_rest": "home_rest_days", "away_rest": "away_rest_days"})
    s["rest_diff"] = (s.home_rest_days - s.away_rest_days).astype(float)
    s["venue_id"] = s.stadium_key
    keep = ["game_id", "season", "game_type", "season_type", "week", "gameday", "gametime", "kickoff_utc", "completed",
            "home", "away", "home_pts", "away_pts", "margin", "neutral_site", "indoor", "roof", "stadium", "stadium_key",
            "venue_id", "city", "state", "country", "lat", "lon", "home_rest_days", "away_rest_days", "rest_diff",
            "div_game", "spread_line", "home_moneyline", "away_moneyline", "home_spread_odds", "away_spread_odds"]
    return s[keep].sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


def add_weather(g):
    """Kickoff-hour wind/temperature/precipitation from Open-Meteo, using the college weather code with an NFL
    cache directory. Indoor games get wind 0, like college domes."""
    from src import weather
    weather.WDIR = NFL / "weather"
    st = g[["venue_id", "lat", "lon"]].drop_duplicates("venue_id")
    base = g.drop(columns=["lat", "lon"])
    return weather.get_weather(base, st)
