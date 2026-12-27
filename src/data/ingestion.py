"""Download raw data. Every file gets a sidecar with its source and retrieval time."""
import json
from datetime import datetime, timezone
from pathlib import Path
import requests

VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/"
FPL = "https://fantasy.premierleague.com/api/"
ODDS = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
RAW = Path("data/raw")


def fetch(url, name, refresh=False):
    path = RAW / name
    if path.exists() and not refresh:
        return path
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    RAW.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps(
        {"source": url, "retrieved": datetime.now(timezone.utc).isoformat()}))
    return path


def season_files(season, refresh=False):
    base = VAASTAV.format(s=season)
    return (fetch(base + "gws/merged_gw.csv", f"players_{season}.csv", refresh),
            fetch(base + "fixtures.csv", f"fixtures_{season}.csv", refresh))


def odds_file(season, refresh=False):
    """Returns None if the odds source cannot be reached."""
    try:
        return fetch(ODDS.format(code=season[2:4] + season[-2:]), f"odds_{season}.csv", refresh)
    except requests.RequestException as e:
        print(f"odds unavailable for {season}: {type(e).__name__}")
        return None


def live():
    """Official FPL feed: current fixtures, scores and player availability."""
    get = lambda p: requests.get(FPL + p, timeout=60).json()
    try:
        return get("bootstrap-static/"), get("fixtures/")
    except (requests.RequestException, ValueError) as e:
        print(f"live FPL feed unavailable ({type(e).__name__}); using repository snapshot")
        return None, None
