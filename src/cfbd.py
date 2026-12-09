"""CollegeFootballData (CFBD) loader for v3: game-level advanced stats and havoc, cached under data/cfbd/.

Key: the CFBD_API_KEY environment variable, or ~/.cfbd_key holding only the key. The key is sent only in the
Authorization header and is never printed or written anywhere else.

Why game-level: CFBD's season-level advanced stats cover the whole season, including games played after the one
being predicted. v3 builds every efficiency feature from per-game stats averaged over games that kicked off before
the game's week (see src/features.py), so no game's result is used before predicting it.
"""
import json
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cfbd"
BASE = "https://api.collegefootballdata.com"
SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
CURRENT_SEASON = 2026


class NoKey(Exception):
    pass


def api_key():
    k = os.environ.get("CFBD_API_KEY", "").strip()
    if not k:
        f = Path.home() / ".cfbd_key"
        k = f.read_text().strip() if f.exists() else ""
    if not k:
        raise NoKey("No CFBD key: create a free key at collegefootballdata.com and save it to ~/.cfbd_key")
    return k


def _get(path):
    req = urllib.request.Request(BASE + path, headers={"Authorization": "Bearer " + api_key(),
                                                       "Accept": "application/json",
                                                       "User-Agent": "betting-model-v3"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def fetch(kind, season, refresh=False):
    """kind: 'advanced' (/stats/game/advanced) or 'havoc' (/stats/game/havoc). One request per season."""
    path = CACHE / f"{kind}_{season}.json"
    if path.exists() and not (refresh and season == CURRENT_SEASON):
        return json.loads(path.read_text())
    data = _get(f"/stats/game/{kind}?year={season}")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    time.sleep(0.3)
    return data


def download(refresh=False):
    for season in SEASONS:
        for kind in ("advanced", "havoc"):
            fetch(kind, season, refresh)


def team_games(refresh=False, download_first=True):
    """One record per team per game: offense and defense per-play numbers from both endpoints."""
    if download_first:
        download(refresh)
    havoc = {}
    for season in SEASONS:
        p = CACHE / f"havoc_{season}.json"
        if p.exists():
            for r in json.loads(p.read_text()):
                havoc[(str(r["gameId"]), r["team"])] = r
    out = []
    for season in SEASONS:
        p = CACHE / f"advanced_{season}.json"
        if not p.exists():
            continue
        for r in json.loads(p.read_text()):
            o, d = r.get("offense") or {}, r.get("defense") or {}
            pp = o.get("passingPlays") or {}
            rp = o.get("rushingPlays") or {}
            n_pass = pp["totalPPA"] / pp["ppa"] if pp.get("ppa") else None
            n_rush = rp["totalPPA"] / rp["ppa"] if rp.get("ppa") else None
            h = havoc.get((str(r["gameId"]), r["team"]), {})
            out.append({
                "game_id": str(r["gameId"]), "team": r["team"], "opponent": r["opponent"],
                "off_ppa": o.get("ppa"), "def_ppa": d.get("ppa"),
                "off_sr": o.get("successRate"), "def_sr": d.get("successRate"),
                "off_expl": o.get("explosiveness"), "def_expl": d.get("explosiveness"),
                "off_havoc": (h.get("offense") or {}).get("havocRate"),       # havoc the offense allowed
                "def_havoc": (h.get("defense") or {}).get("havocRate"),       # havoc the defense created
                "plays": o.get("plays"),
                "pass_share": (n_pass / (n_pass + n_rush)) if n_pass is not None and n_rush and
                              (n_pass + n_rush) > 0 else None,
            })
    return out
