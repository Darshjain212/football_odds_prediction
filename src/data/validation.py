"""Fail loudly before bad data reaches the model."""
import pandas as pd


def validate(matches, players):
    problems = []
    if matches.match_id.duplicated().any():
        problems.append("duplicate match ids")
    if matches[["home", "away"]].isna().any().any():
        problems.append("unmapped team ids")
    done = matches[matches.finished]
    if done[["hg", "ag"]].isna().any().any() or (done[["hg", "ag"]] < 0).any().any():
        problems.append("finished match with missing or negative score")
    if (matches.home == matches.away).any():
        problems.append("team playing itself")
    if not players.minutes.between(0, 130).all():
        problems.append("minutes out of range")
    if players[["xg", "xa"]].isna().any().any() or (players[["xg", "xa"]] < 0).any().any():
        problems.append("bad xG or xA")
    if problems:
        raise ValueError("; ".join(problems))


def stale_matches(matches, now=None):
    """Matches that should have finished but have no result: the feed is behind."""
    now = now or pd.Timestamp.now(tz="UTC")
    return matches[~matches.finished & (matches.kickoff < now - pd.Timedelta(days=3))]
