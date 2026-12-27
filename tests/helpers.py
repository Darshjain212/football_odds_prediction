import numpy as np
import pandas as pd


def league(rounds=4, teams=6, seed=1):
    rng = np.random.default_rng(seed)
    strength = np.linspace(-0.6, 0.6, teams)
    matches, players = [], []
    date = pd.Timestamp("2024-01-06", tz="UTC")
    fixture = 0
    for _ in range(rounds):
        for i in range(teams):
            for j in range(teams):
                if i == j:
                    continue
                fixture += 1
                matches.append(dict(match_id=f"s-{fixture}", season="s", kickoff=date, finished=True,
                                    home=f"T{i}", away=f"T{j}",
                                    hg=rng.poisson(np.exp(0.2 + strength[i] - strength[j])),
                                    ag=rng.poisson(np.exp(strength[j] - strength[i]))))
                for t, is_home in [(i, True), (j, False)]:
                    for k in range(11):
                        players.append(dict(season="s", fixture=fixture, kickoff=date, player=f"P{t}-{k}",
                                            team=f"T{t}", position="MID", was_home=is_home, minutes=90,
                                            xg=0.02 * (t + 1), xa=0.02))
        date += pd.Timedelta(days=7)
    return pd.DataFrame(matches), pd.DataFrame(players), date
