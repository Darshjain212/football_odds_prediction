"""Chronological evaluation: refit at the start of each week, score that week's matches.

    python -m src.evaluation.walk_forward
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from ..data.preprocessing import build
from ..data.validation import validate
from ..models.forecasting import Forecaster, week_start
from .metrics import log_loss, brier, calibration
from .market_comparison import COLS, market_probs, paired


def run(matches, players, seasons, kind, xi, prior_sd):
    f = Forecaster(matches, players, kind, xi, prior_sd)
    test = matches[matches.finished & matches.season.isin(seasons)]
    rows = []
    for wk, games in test.groupby(test.kickoff.map(week_start)):
        f.fit(wk)
        for g in games.itertuples():
            y = 0 if g.hg > g.ag else 1 if g.hg == g.ag else 2
            rows.append([g.match_id, g.season, wk, y, *f.predict(g.home, g.away)])
    return pd.DataFrame(rows, columns=["match_id", "season", "week", "y", "pH", "pD", "pA"])


def base_rates(matches, pred):
    """Baseline: outcome frequencies of all earlier matches."""
    done = matches[matches.finished]
    y = np.select([done.hg > done.ag, done.hg == done.ag], [0, 1], 2)
    out = []
    for wk in pred.week:
        c = np.bincount(y[done.kickoff < wk], minlength=3) + 1
        out.append(c / c.sum())
    return np.array(out)


def main():
    cfg = yaml.safe_load(open("configs/config.yaml"))
    matches, players = build(cfg)
    validate(matches, players)
    # hyperparameters are chosen with Model A on development seasons only
    grid = {}
    for xi in [0.001, 0.002, 0.004]:
        p = run(matches, players, cfg["dev_seasons"], "A", xi, cfg["model"]["prior_sd"])
        grid[xi] = log_loss(p[["pH", "pD", "pA"]].to_numpy(), p.y.to_numpy()).mean()
    xi = min(grid, key=grid.get)
    print("development log loss by xi:", {k: round(v, 4) for k, v in grid.items()})

    preds = {k: run(matches, players, cfg["test_seasons"], k, xi, cfg["model"]["prior_sd"])
             for k in "ABC"}
    ref = preds["A"]
    probs = {k: v[["pH", "pD", "pA"]].to_numpy() for k, v in preds.items()}
    probs["Baseline"] = base_rates(matches, ref)
    y, weeks = ref.y.to_numpy(), ref.week
    odds = matches.set_index("match_id").loc[ref.match_id, COLS].to_numpy(float)
    have = ~np.isnan(odds).any(1)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "market.csv").unlink(missing_ok=True)
    if have.any():  # every model is scored against the market on the same matches
        mk = market_probs(odds[have])
        rows = []
        for k, p in list(probs.items()) + [("Market", mk)]:
            q = p if k == "Market" else p[have]
            row = {"model": k, "matches": int(have.sum()), "log_loss": log_loss(q, y[have]).mean(),
                   "brier": brier(q, y[have]).mean()}
            if k != "Market":
                d = paired(q, mk, y[have], weeks[have])["log_loss"]
                row.update(diff_vs_market=d["diff"], ci_low=d["lo"], ci_high=d["hi"])
            rows.append(row)
        pd.DataFrame(rows).to_csv(out / "market.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("NO MARKET COMPARISON: no closing odds were available")

    summary = [{"model": k, "matches": len(y), "log_loss": log_loss(p, y).mean(),
                "brier": brier(p, y).mean()} for k, p in probs.items()]
    diffs = {f"{k} minus A": paired(probs[k], probs["A"], y, weeks) for k in probs if k != "A"}
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.concat([calibration(p, y).assign(model=k) for k, p in probs.items()]).to_csv(
        out / "calibration.csv", index=False)
    pd.concat([v.assign(model=k) for k, v in preds.items()]).to_csv(out / "predictions.csv", index=False)
    by_season = [{"model": k, "season": s, "log_loss": log_loss(p[ref.season == s], y[ref.season == s]).mean()}
                 for k, p in probs.items() for s in cfg["test_seasons"]]
    pd.DataFrame(by_season).to_csv(out / "by_season.csv", index=False)
    (out / "differences.json").write_text(json.dumps({"xi": xi, "differences": diffs}, indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps(diffs, indent=1))


if __name__ == "__main__":
    main()
