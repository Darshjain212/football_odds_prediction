"""Append-only forecast archive. Database triggers block edits and deletes."""
import sqlite3
from pathlib import Path
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts(
  match_id TEXT, season TEXT, kickoff TEXT, home TEXT, away TEXT,
  p_home REAL, p_draw REAL, p_away REAL,
  created_at TEXT, published_at TEXT, data_cutoff TEXT,
  model_name TEXT, model_version TEXT, data_version TEXT,
  odds_home REAL, odds_draw REAL, odds_away REAL, odds_source TEXT, odds_time TEXT,
  UNIQUE(match_id, model_name, model_version, data_version),
  CHECK(published_at < kickoff));
CREATE TABLE IF NOT EXISTS results(match_id TEXT PRIMARY KEY, hg INTEGER, ag INTEGER, recorded_at TEXT);
""" + "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_{op} BEFORE {op} ON {t} "
    f"BEGIN SELECT RAISE(ABORT, 'archive is append-only'); END;"
    for t in ("forecasts", "results") for op in ("UPDATE", "DELETE"))


class Archive:
    def __init__(self, path="data/processed/forecasts.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def add(self, table, row):
        """Insert once. A repeat is ignored; an existing record is never replaced."""
        cols = ",".join(row)
        marks = ",".join("?" * len(row))
        with self.db:
            exists = self.db.execute(
                f"SELECT 1 FROM {table} WHERE " + (
                    "match_id=?" if table == "results" else
                    "match_id=? AND model_name=? AND model_version=? AND data_version=?"),
                [row["match_id"]] if table == "results" else
                [row[k] for k in ("match_id", "model_name", "model_version", "data_version")]).fetchone()
            if exists:
                return False
            self.db.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(row.values()))
        return True

    def read(self):
        return pd.read_sql("SELECT f.*, r.hg, r.ag FROM forecasts f LEFT JOIN results r "
                           "USING(match_id) ORDER BY kickoff", self.db)
