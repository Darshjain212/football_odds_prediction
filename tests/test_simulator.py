import numpy as np
from src.models.forecasting import Forecaster
from src.simulation.season_simulator import simulate, rank
from tests.helpers import league


def test_probabilities_add_up_and_seed_reproduces():
    m, p, end = league()
    m.loc[m.index[-10:], "finished"] = False
    f = Forecaster(m, p).fit(end)
    a, b = simulate(f, m, 300, 7), simulate(f, m, 300, 7)
    assert a.equals(b)
    assert np.isclose(a.title.sum(), 1) and np.isclose(a.relegation.sum(), 3)


def test_head_to_head_breaks_a_full_tie():
    order = rank([10, 10], [0, 0], [5, 5], [(0, 1), (1, 0)], [2, 0], [1, 0], np.random.default_rng(0))
    assert order == [0, 1]
