"""Models A (team), B (rolling players) and C (latent player states) behind one interface."""
import pandas as pd
from .dixon_coles import DixonColes
from ..features.player_features import PlayerFeatures

VERSION = "1.0.0"
MODES = {"A": None, "B": "rolling", "C": "state"}


def week_start(ts):
    return ts.normalize() - pd.Timedelta(days=ts.weekday())


class Forecaster:
    def __init__(self, matches, players, kind="A", xi=0.002, prior_sd=0.35):
        self.matches, self.kind, self.xi, self.prior_sd = matches.copy(), kind, xi, prior_sd
        self.features = PlayerFeatures(players, MODES[kind]) if MODES[kind] else None
        self.matches["fh"] = 0.0
        self.matches["fa"] = 0.0
        self._done = set()

    def _fill_training_features(self, cutoff):
        """Each past match gets the feature as it stood at the start of its own week."""
        m = self.matches
        todo = m[m.finished & (m.kickoff < cutoff) & ~m.index.isin(self._done)]
        for wk, g in todo.groupby(todo.kickoff.map(week_start)):
            s = self.features.team_strength(wk)
            m.loc[g.index, "fh"] = g.home.map(s).fillna(0.0)
            m.loc[g.index, "fa"] = g.away.map(s).fillna(0.0)
        self._done.update(todo.index)

    def fit(self, cutoff, availability=None):
        self.strength = {}
        if self.features:
            self._fill_training_features(cutoff)
            self.strength = self.features.team_strength(cutoff, availability)
        self.model = DixonColes(self.xi, self.prior_sd).fit(self.matches, cutoff)
        return self

    def covariates(self, home, away):
        return self.strength.get(home, 0.0), self.strength.get(away, 0.0)

    def predict(self, home, away):
        return self.model.predict(home, away, *self.covariates(home, away))
