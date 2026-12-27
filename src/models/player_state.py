"""Latent player rate as a Gamma-Poisson discount filter (a simple dynamic state-space model).

The rate drifts over time: before each new match the evidence is discounted by DELTA,
then updated with observed xG+xA and minutes. xGI is continuous, so this is a
quasi-likelihood, not a full generative model.
"""
DELTA = 0.95


def filtered_path(values, exposure, prior_rate, prior_strength, delta=DELTA):
    a, b = prior_rate * prior_strength, prior_strength
    path = []
    for y, n in zip(values, exposure):
        # discount towards the position prior, so idle evidence fades
        a = delta * a + (1 - delta) * prior_rate * prior_strength + y
        b = delta * b + (1 - delta) * prior_strength + n
        path.append(a / b)
    return path


def filtered_rate(values, exposure, prior_rate, prior_strength, delta=DELTA):
    path = filtered_path(values, exposure, prior_rate, prior_strength, delta)
    return path[-1] if path else prior_rate
