import pandas as pd
import pytest
from src.data.validation import validate, stale_matches
from tests.helpers import league


def test_good_data_passes_and_bad_score_fails():
    m, p, _ = league()
    validate(m, p)
    m.loc[0, "hg"] = -1
    with pytest.raises(ValueError, match="score"):
        validate(m, p)


def test_stale_detection():
    m, _, _ = league()
    m.loc[0, "finished"] = False
    assert len(stale_matches(m, m.kickoff.max() + pd.Timedelta(days=10))) == 1
