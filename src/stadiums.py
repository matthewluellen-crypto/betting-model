"""Stadium coordinates.

Coordinates are not typed in from memory. Each venue's city and state come
from ESPN's venue address and are looked up with the Open-Meteo geocoding
API (no key). A result is accepted only when the geocoder returns a place
in the same country and state; otherwise the venue gets no coordinates and
its games get no weather (logged in data/stadiums_missing.csv).

City-level coordinates are adequate for weather: the weather grid is about
10 km, larger than the distance from a stadium to its city center.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "stadiums.csv"
MISSING = ROOT / "data" / "stadiums_missing.csv"
GEO = "https://geocoding-api.open-meteo.com/v1/search?{q}"

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}
COUNTRY_CODES = {"USA": "US", "Ireland": "IE", "Puerto Rico": "PR", "Mexico": "MX",
                 "Germany": "DE", "Australia": "AU", "England": "GB", "United Kingdom": "GB"}


def _geocode(city, state, country):
    cc = COUNTRY_CODES.get(country or "USA")
    if not city or not cc:
        return None
    q = urllib.parse.urlencode({"name": city, "count": 20, "language": "en",
                                "format": "json", "countryCode": cc})
    req = urllib.request.Request(GEO.format(q=q), headers={"User-Agent": "betting-model-v1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.loads(r.read()).get("results", [])
    time.sleep(0.15)
    want_state = US_STATES.get(state) if cc == "US" else None
    for hit in res:
        if want_state is None or hit.get("admin1") == want_state:
            return hit["latitude"], hit["longitude"], f"{hit['name']}, {hit.get('admin1', '')}"
    return None


def build_stadiums(games):
    venues = (games[["venue_id", "venue", "venue_city", "venue_state", "venue_country", "indoor"]]
              .drop_duplicates("venue_id"))
    have = pd.read_csv(OUT, dtype={"venue_id": str}) if OUT.exists() else pd.DataFrame(columns=["venue_id"])
    new = venues[~venues.venue_id.isin(have.venue_id)]
    rows, missing = [], []
    for v in new.itertuples():
        hit = _geocode(v.venue_city, v.venue_state, v.venue_country)
        if hit:
            rows.append({"venue_id": v.venue_id, "venue": v.venue, "city": v.venue_city,
                         "state": v.venue_state, "lat": hit[0], "lon": hit[1],
                         "source": f"Open-Meteo geocoding: {hit[2]}"})
        else:
            missing.append({"venue_id": v.venue_id, "venue": v.venue, "city": v.venue_city,
                            "state": v.venue_state, "country": v.venue_country})
    out = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(OUT, index=False)
    old_missing = pd.read_csv(MISSING, dtype={"venue_id": str}) if MISSING.exists() else pd.DataFrame()
    miss = pd.concat([old_missing, pd.DataFrame(missing)], ignore_index=True)
    if len(miss):
        miss = miss.drop_duplicates("venue_id")
        miss = miss[~miss.venue_id.isin(out.venue_id)]
    miss.to_csv(MISSING, index=False)
    return out
