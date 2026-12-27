import numpy as np
from .metrics import log_loss, brier, bootstrap_ci

COLS = ["AvgCH", "AvgCD", "AvgCA"]


def market_probs(odds):
    """Proportional margin removal (baseline de-vig method)."""
    q = 1 / np.asarray(odds, float)
    return q / q.sum(axis=-1, keepdims=True)


def paired(a, b, y, weeks):
    """Mean score differences a - b with intervals; negative favours a."""
    out = {}
    for name, f in [("log_loss", log_loss), ("brier", brier)]:
        d = f(a, y) - f(b, y)
        lo, hi = bootstrap_ci(d, weeks)
        out[name] = {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
    return out
