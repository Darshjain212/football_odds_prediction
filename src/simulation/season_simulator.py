"""Monte Carlo completion of a season, with model parameter uncertainty."""
import numpy as np
import pandas as pd


def head_to_head(teams, played):
    """(points, away goals) among tied teams. played: iterable of (home, away, hg, ag)."""
    pts, away = dict.fromkeys(teams, 0), dict.fromkeys(teams, 0)
    for h, a, x, y in played:
        if h in pts and a in pts:
            pts[h] += 3 if x > y else 1 if x == y else 0
            pts[a] += 3 if y > x else 1 if x == y else 0
            away[a] += y
    return {t: (pts[t], away[t]) for t in teams}


def rank(points, gd, gf, fixtures, hg, ag, rng):
    """Premier League order: points, GD, goals, head-to-head points, then away goals.
    A tie that survives all of these (a play-off in reality) is split at random."""
    keys = list(zip(points, gd, gf))
    order = sorted(range(len(keys)), key=lambda t: (keys[t], rng.random()), reverse=True)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and keys[order[j]] == keys[order[i]]:
            j += 1
        if j - i > 1:
            h = head_to_head(order[i:j], ((f[0], f[1], x, y) for f, x, y in zip(fixtures, hg, ag)))
            order[i:j] = sorted(order[i:j], key=h.get, reverse=True)
        i = j
    return order


def simulate(forecaster, season_matches, n=10000, seed=42, deductions=None):
    rng = np.random.default_rng(seed)
    m = season_matches
    teams = sorted(set(m.home) | set(m.away))
    ix = {t: i for i, t in enumerate(teams)}
    fixtures = [(ix[h], ix[a]) for h, a in zip(m.home, m.away)]
    draw = rng.integers(0, len(forecaster.model.samples), n)  # one parameter set per season
    hg, ag = np.zeros((len(m), n), int), np.zeros((len(m), n), int)
    for k, g in enumerate(m.itertuples()):
        if g.finished:
            hg[k], ag[k] = int(g.hg), int(g.ag)
            continue
        mats = forecaster.model.score_matrices(g.home, g.away, *forecaster.covariates(g.home, g.away))
        size = mats.shape[1]
        cdf = mats.reshape(len(mats), -1).cumsum(1)
        cell = np.minimum((cdf[draw] < rng.random(n)[:, None]).sum(1), size * size - 1)
        hg[k], ag[k] = np.divmod(cell, size)
    pts, gf, ga = (np.zeros((len(teams), n), int) for _ in range(3))
    for k, (h, a) in enumerate(fixtures):
        pts[h] += np.where(hg[k] > ag[k], 3, (hg[k] == ag[k]).astype(int))
        pts[a] += np.where(ag[k] > hg[k], 3, (hg[k] == ag[k]).astype(int))
        gf[h] += hg[k]; ga[h] += ag[k]; gf[a] += ag[k]; ga[a] += hg[k]
    for team, lost in (deductions or {}).items():
        pts[ix[team]] -= lost
    counts = np.zeros((len(teams), len(teams)))
    for s in range(n):
        order = rank(pts[:, s], gf[:, s] - ga[:, s], gf[:, s], fixtures, hg[:, s], ag[:, s], rng)
        counts[order, np.arange(len(teams))] += 1
    p = counts / n
    out = pd.DataFrame({"team": teams, "title": p[:, 0], "top4": p[:, :4].sum(1),
                        "relegation": p[:, -3:].sum(1), "expected_points": pts.mean(1),
                        "expected_position": p @ np.arange(1, len(teams) + 1)})
    positions = pd.DataFrame(p, columns=[f"pos_{i}" for i in range(1, len(teams) + 1)])
    return pd.concat([out, positions], axis=1).sort_values("expected_position")
