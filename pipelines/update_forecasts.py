"""Ingest, validate, settle results, forecast upcoming fixtures, simulate the season.

    python -m pipelines.update_forecasts              # normal scheduled run
    python -m pipelines.update_forecasts --allow-stale  # simulate from old data, publish nothing
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import pandas as pd
import requests
import yaml
from src.data import ingestion
from src.data.preprocessing import build, ODDS_NAMES, TEAM_ALIASES
from src.data.validation import validate, stale_matches
from src.models.forecasting import Forecaster, VERSION
from src.simulation.season_simulator import simulate
from src.storage.database import Archive

log = logging.getLogger("pipeline")


def overlay_live(matches, season):
    """Replace snapshot scores and kickoffs with the official feed, when reachable."""
    boot, fixtures = ingestion.live()
    if boot is None:
        return matches, None
    names = {t["id"]: TEAM_ALIASES.get(t["name"], t["name"]) for t in boot["teams"]}
    matches = matches.set_index("match_id")
    for f in fixtures:
        mid = f"{season}-{f['id']}"
        if f["kickoff_time"] is None or mid not in matches.index:
            continue
        if (matches.at[mid, "home"], matches.at[mid, "away"]) != (names[f["team_h"]], names[f["team_a"]]):
            raise ValueError(f"live fixture {mid} does not match the snapshot")
        matches.at[mid, "kickoff"] = pd.Timestamp(f["kickoff_time"])
        matches.at[mid, "finished"] = bool(f["finished"])
        if f["finished"]:
            matches.loc[mid, ["hg", "ag"]] = f["team_h_score"], f["team_a_score"]
    availability = {f"{p['first_name']} {p['second_name']}": p["chance_of_playing_next_round"] / 100
                    for p in boot["elements"] if p["chance_of_playing_next_round"] is not None}
    return matches.reset_index(), availability


def upcoming_odds():
    """Pre-match average odds keyed by (home, away); empty if the source is unreachable."""
    try:
        path = ingestion.fetch("https://www.football-data.co.uk/fixtures.csv", "upcoming.csv", True)
    except requests.RequestException:
        log.warning("upcoming odds unavailable")
        return {}
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[d.Div == "E0"].replace({"HomeTeam": ODDS_NAMES, "AwayTeam": ODDS_NAMES})
    return {(r.HomeTeam, r.AwayTeam): (r.AvgH, r.AvgD, r.AvgA) for r in d.itertuples()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-stale", action="store_true")
    args = ap.parse_args()
    Path("results").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("results/pipeline.log")])
    cfg = yaml.safe_load(open("configs/config.yaml"))
    season = cfg["current_season"]
    matches, players = build(cfg, refresh=True, with_odds=False)
    matches, availability = overlay_live(matches, season)
    validate(matches, players)
    now = pd.Timestamp.now(tz="UTC")
    stale = stale_matches(matches, now)
    if len(stale) and not args.allow_stale:
        log.error("%d past matches lack results: data is stale, nothing published", len(stale))
        raise SystemExit(1)

    archive = Archive()
    for g in matches[matches.finished & (matches.season == season)].itertuples():
        archive.add("results", {"match_id": g.match_id, "hg": int(g.hg), "ag": int(g.ag),
                                "recorded_at": now.isoformat()})

    done = matches[matches.finished]
    data_version = hashlib.sha256(
        done[["match_id", "hg", "ag"]].to_csv(index=False).encode()).hexdigest()[:12]
    forecaster = Forecaster(matches, players, cfg["production_model"], **cfg["model"]).fit(now, availability)

    if not len(stale):
        odds = upcoming_odds()
        soon = matches[~matches.finished & (matches.kickoff > now)
                       & (matches.kickoff <= now + pd.Timedelta(days=cfg["horizon_days"]))]
        added = 0
        for g in soon.itertuples():
            p = forecaster.predict(g.home, g.away)
            o = odds.get((g.home, g.away))
            stamp = pd.Timestamp.now(tz="UTC")
            if stamp >= g.kickoff:
                continue
            added += archive.add("forecasts", {
                "match_id": g.match_id, "season": season, "kickoff": g.kickoff.isoformat(),
                "home": g.home, "away": g.away,
                "p_home": float(p[0]), "p_draw": float(p[1]), "p_away": float(p[2]),
                "created_at": stamp.isoformat(), "published_at": stamp.isoformat(),
                "data_cutoff": now.isoformat(), "model_name": cfg["production_model"],
                "model_version": VERSION, "data_version": data_version,
                "odds_home": float(o[0]) if o else None, "odds_draw": float(o[1]) if o else None,
                "odds_away": float(o[2]) if o else None,
                "odds_source": "football-data.co.uk average" if o else None,
                "odds_time": stamp.isoformat() if o else None})
        log.info("published %d new forecasts", added)

    table = simulate(forecaster, matches[matches.season == season], cfg["simulations"],
                     cfg["seed"], cfg["points_deductions"])
    table.to_csv("results/season_forecast.csv", index=False)
    Path("results/season_meta.json").write_text(json.dumps({
        "created_at": now.isoformat(), "last_result": str(done.kickoff.max()),
        "stale": bool(len(stale)), "model": cfg["production_model"],
        "simulations": cfg["simulations"], "data_version": data_version}))
    snap = forecaster.features or Forecaster(matches, players, "C").features
    snap.mode = "state"
    snap.cache.clear()
    snap.snapshot(now).to_csv("results/player_states.csv", index=False)
    log.info("season simulation written")


if __name__ == "__main__":
    main()
