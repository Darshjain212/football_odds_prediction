import numpy as np
import pandas as pd


def log_loss(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))


def brier(p, y):
    return ((p - np.eye(3)[y]) ** 2).sum(1)


def calibration(p, y, bins=10):
    """Predicted against observed frequency, pooling all three outcomes."""
    flat, hit = p.ravel(), np.eye(3)[y].ravel()
    b = np.minimum((flat * bins).astype(int), bins - 1)
    return (pd.DataFrame({"bin": b, "predicted": flat, "observed": hit}).groupby("bin")
            .agg(predicted=("predicted", "mean"), observed=("observed", "mean"),
                 n=("observed", "size")).reset_index())


def bootstrap_ci(values, groups, n=4000, seed=0):
    """95% interval for a mean, resampling whole match weeks."""
    g = pd.DataFrame({"v": values, "g": groups}).groupby("g").v.agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [0.025, 0.975])
