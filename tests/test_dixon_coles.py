import numpy as np
import pytest
from src.models.forecasting import Forecaster
from src.models.player_state import filtered_rate
from tests.helpers import league


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_probabilities_and_ordering(kind):
    m, p, end = league()
    pred = Forecaster(m, p, kind).fit(end).predict("T5", "T0")
    assert pred.sum() == pytest.approx(1)
    assert pred[0] > pred[2]


def test_state_filter_tracks_recent_form():
    rising = filtered_rate([0] * 10 + [1] * 10, np.ones(20), 0.3, 5)
    falling = filtered_rate([1] * 10 + [0] * 10, np.ones(20), 0.3, 5)
    assert rising > falling
