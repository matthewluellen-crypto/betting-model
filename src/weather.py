"""Kickoff-hour weather from Open-Meteo (no key).

Past games: archive API (ERA5-based reanalysis). The archive runs a few days
behind, so any game it has no value for is retried on the forecast API,
which also serves recent past days. Future games (the demo set) use the
forecast API, which is a forecast and will change as kickoff approaches.

All games on one UTC date are fetched in a single multi-location call and
cached as data/weather/<api>_<date>.json.
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WDIR = ROOT / "data" / "weather"
APIS = {"archive": "https://archive-api.open-meteo.com/v1/archive",
        "forecast": "https://api.open-meteo.com/v1/forecast"}
VARS = "wind_speed_10m,temperature_2m,precipitation"


def _fetch_date(api, date, coords):
    """coords: list of (lat, lon). Returns list of hourly dicts, one per location."""
    key = "_".join(f"{a:.3f},{b:.3f}" for a, b in coords)
    path = WDIR / f"{api}_{date}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("key") == key:
            return cached["data"]
    url = (f"{APIS[api]}?latitude={','.join(f'{a:.4f}' for a, _ in coords)}"
           f"&longitude={','.join(f'{b:.4f}' for _, b in coords)}"
           f"&start_date={date}&end_date={date}&hourly={VARS}&timezone=GMT"
           f"&wind_speed_unit=mph&temperature_unit=fahrenheit&precipitation_unit=inch")
    req = urllib.request.Request(url, headers={"User-Agent": "betting-model-v1"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                time.sleep(60)
                continue
            raise
    if isinstance(data, dict):
        data = [data]
    data = [d["hourly"] for d in data]
    WDIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"key": key, "data": data}))
    time.sleep(0.5)
    return data


def _lookup(api, games):
    out = {}
    for date, grp in games.groupby(games.kickoff_utc.dt.strftime("%Y-%m-%d")):
        coords = list(zip(grp.lat, grp.lon))
        hourly = _fetch_date(api, date, coords)
        for (gid, ko), h in zip(zip(grp.game_id, grp.kickoff_utc), hourly):
            stamp = ko.floor("h").strftime("%Y-%m-%dT%H:%M")
            if stamp in h["time"]:
                i = h["time"].index(stamp)
                w = h["wind_speed_10m"][i]
                if w is not None:
                    out[gid] = {"wind_mph": w, "temp_f": h["temperature_2m"][i],
                                "precip_in": h["precipitation"][i], "weather_source": api}
    return out


def get_weather(games, stadiums):
    """Return games with wind_mph, temp_f, precip_in, weather_source, weather_note."""
    g = games.merge(stadiums[["venue_id", "lat", "lon"]], on="venue_id", how="left")
    g["wind_mph"] = None
    g["temp_f"] = None
    g["precip_in"] = None
    g["weather_source"] = None
    g["weather_note"] = ""
    dome = g.indoor == 1
    g.loc[dome, ["wind_mph", "weather_source"]] = [0.0, "dome"]
    nocoord = ~dome & g.lat.isna()
    g.loc[nocoord, "weather_note"] = "no stadium coordinates, weather skipped"
    todo = g[~dome & ~nocoord]
    today = pd.Timestamp.now(tz="UTC").floor("D")
    past = todo[todo.kickoff_utc < today - pd.Timedelta(days=1)]
    found = _lookup("archive", past)
    retry = todo[~todo.game_id.isin(found)]
    retry = retry[retry.kickoff_utc < today + pd.Timedelta(days=15)]
    found.update(_lookup("forecast", retry))
    for gid, w in found.items():
        idx = g.index[g.game_id == gid]
        for k, val in w.items():
            g.loc[idx, k] = val
    left = ~dome & ~nocoord & ~g.game_id.isin(found)
    g.loc[left, "weather_note"] = "no weather value returned"
    for c in ["wind_mph", "temp_f", "precip_in"]:
        g[c] = pd.to_numeric(g[c])
    return g.drop(columns=["lat", "lon"])
