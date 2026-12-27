"""Team attacking strength built from the players expected to play, using only past data."""
import numpy as np
import pandas as pd
from ..models.player_state import filtered_rate

PRIOR_90S = 5.0  # pseudo-matches pulling small samples towards the position average


class PlayerFeatures:
    def __init__(self, players, mode="rolling"):
        self.p = players.assign(xgi=players.xg + players.xa)
        self.mode, self.cache = mode, {}

    def snapshot(self, cutoff):
        """One row per player and current team, as known strictly before the cutoff."""
        if cutoff in self.cache:
            return self.cache[cutoff]
        past = self.p[(self.p.kickoff < cutoff) & (self.p.kickoff > cutoff - pd.Timedelta(days=540))]
        rows = []
        if len(past):
            tot = past.groupby("position")[["xgi", "minutes"]].sum()
            prior = (tot.xgi / (tot.minutes / 90).clip(lower=1)).to_dict()
            recent_games = {t: set(g.drop_duplicates(["season", "fixture"]).tail(5)
                                   [["season", "fixture"]].itertuples(index=False, name=None))
                            for t, g in past.groupby("team")}
            latest_team = past.groupby("player").team.last()
            for player, g in past.groupby("player", sort=False):
                team = latest_team[player]
                games = recent_games[team]
                mins = sum(m for s, f, m, t in zip(g.season, g.fixture, g.minutes, g.team)
                           if t == team and (s, f) in games) / len(games)
                if mins == 0:
                    continue
                played = g[g.minutes > 0]
                base = prior.get(g.position.iloc[-1], 0.1)
                x, n = played.xgi.to_numpy(), played.minutes.to_numpy() / 90
                if self.mode == "state":
                    rate = filtered_rate(x, n, base, PRIOR_90S)
                else:
                    rate = (x[-10:].sum() + base * PRIOR_90S) / (n[-10:].sum() + PRIOR_90S)
                rows.append((player, team, g.position.iloc[-1], mins, rate))
        out = pd.DataFrame(rows, columns=["player", "team", "position", "exp_minutes", "rate"])
        self.cache[cutoff] = out
        return out

    def team_strength(self, cutoff, availability=None):
        """Log strength relative to the league average at the cutoff (0 = average or unknown)."""
        s = self.snapshot(cutoff)
        if s.empty:
            return {}
        weight = s.exp_minutes.copy()
        if availability:  # live forecasts only: no reliable historical record exists
            weight *= s.player.map(availability).fillna(1.0)
        # Rescale to 11 full players so that absences are replaced by team-mates.
        total = (weight / 90 * s.rate).groupby(s.team).sum() / weight.groupby(s.team).sum() * 990
        total = total[total > 0]
        return (np.log(total) - np.log(total).mean()).to_dict()
