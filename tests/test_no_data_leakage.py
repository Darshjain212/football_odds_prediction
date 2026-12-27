import numpy as np
import pandas as pd
import sqlite3
import pytest
from src.models.forecasting import Forecaster
from src.storage.database import Archive
from tests.helpers import league


@pytest.mark.parametrize("kind", ["A", "B", "C"])
def test_changing_the_future_changes_nothing(kind):
    m, p, _ = league()
    cut = pd.Timestamp("2024-01-22", tz="UTC")
    before = Forecaster(m, p, kind).fit(cut).predict("T1", "T2")
    m2, p2 = m.copy(), p.copy()
    m2.loc[m2.kickoff >= cut, "hg"] = 9
    p2.loc[p2.kickoff >= cut, ["xg", "minutes"]] = 0
    assert np.allclose(before, Forecaster(m2, p2, kind).fit(cut).predict("T1", "T2"))


def test_archive_is_append_only(tmp_path):
    a = Archive(tmp_path / "a.db")
    row = {"match_id": "1", "hg": 1, "ag": 0, "recorded_at": "now"}
    assert a.add("results", row) and not a.add("results", row)
    for sql in ["UPDATE results SET hg=5", "DELETE FROM results"]:
        with pytest.raises(sqlite3.IntegrityError):
            a.db.execute(sql)
