"""Raw files to two tables: matches (one row per fixture) and players (one per appearance)."""
import pandas as pd
from . import ingestion

ODDS_NAMES = {"Man United": "Man Utd", "Tottenham": "Spurs", "Sheffield United": "Sheffield Utd"}
# one spelling per club across seasons and sources
TEAM_ALIASES = {"Ipswich Town": "Ipswich", "Hull City": "Hull", "Coventry City": "Coventry"}
ODDS_COLS = ["B365H", "B365D", "B365A", "AvgCH", "AvgCD", "AvgCA"]


def players_table(path, season):
    d = pd.read_csv(path)
    d = d[d.position != "AM"]  # assistant-manager entries are not players
    d = d.rename(columns={"name": "player", "expected_goals": "xg", "expected_assists": "xa"})
    d["kickoff"] = pd.to_datetime(d.kickoff_time, utc=True)
    d["position"] = d.position.replace({"GKP": "GK"})
    d["season"] = season
    d["team"] = d.team.replace(TEAM_ALIASES)
    return d[["season", "fixture", "kickoff", "player", "team", "position", "was_home",
              "minutes", "xg", "xa", "team_h_score", "team_a_score"]]


def team_names(players, fixtures):
    """Map this season's numeric team ids to names."""
    home = players[players.was_home].drop_duplicates("fixture")[["fixture", "team"]]
    m = fixtures.merge(home, left_on="id", right_on="fixture")
    names = dict(zip(m.team_h, m.team))
    away = players[~players.was_home].drop_duplicates("fixture")[["fixture", "team"]]
    m = fixtures.merge(away, left_on="id", right_on="fixture")
    names.update(zip(m.team_a, m.team))
    return names


def matches_table(fixtures, names, season):
    f = fixtures.copy()
    f["home"], f["away"] = f.team_h.map(names), f.team_a.map(names)
    f["kickoff"] = pd.to_datetime(f.kickoff_time, utc=True)
    f["season"] = season
    f["finished"] = f.finished.astype(str).str.lower() == "true"
    f["match_id"] = season + "-" + f.id.astype(str)
    f = f.rename(columns={"team_h_score": "hg", "team_a_score": "ag"})
    return f[["match_id", "season", "kickoff", "home", "away", "hg", "ag", "finished"]]


def add_odds(matches, season):
    path = ingestion.odds_file(season)
    if path is None:
        return matches
    o = pd.read_csv(path, encoding="utf-8-sig")
    o = o.rename(columns={"HomeTeam": "home", "AwayTeam": "away"})
    o[["home", "away"]] = o[["home", "away"]].replace(ODDS_NAMES)
    o["season"] = season
    keep = [c for c in ODDS_COLS if c in o]
    return matches.merge(o[["season", "home", "away"] + keep], how="left",
                         on=["season", "home", "away"])


def build(cfg, refresh=False, with_odds=True):
    matches, players = [], []
    for season in cfg["history"] + [cfg["current_season"]]:
        current = season == cfg["current_season"]
        pp, fp = ingestion.season_files(season, refresh and current)
        p, f = players_table(pp, season), pd.read_csv(fp)
        m = matches_table(f, team_names(p, f), season)
        if with_odds:
            m = add_odds(m, season)
        matches.append(m)
        players.append(p)
    matches = pd.concat(matches, ignore_index=True)
    for c in ODDS_COLS:
        if c not in matches:
            matches[c] = float("nan")
    return (matches.sort_values("kickoff").reset_index(drop=True),
            pd.concat(players, ignore_index=True).sort_values("kickoff").reset_index(drop=True))
