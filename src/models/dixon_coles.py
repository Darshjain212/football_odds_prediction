"""Time-weighted Dixon-Coles with Gaussian priors and a Laplace posterior.

log(home goals) = mu + home + attack[h] - defence[a] + beta * f_home
log(away goals) = mu + attack[a] - defence[h] + beta * f_away
f is an optional pre-match player strength feature (0 for the team-only model).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10


class DixonColes:
    def __init__(self, xi=0.002, prior_sd=0.4):
        self.xi, self.prior_sd = xi, prior_sd  # daily decay, team-strength prior

    def fit(self, df, as_of):
        past = df[df.finished & (df.kickoff < as_of)]  # strictly earlier matches only
        self.teams = {t: i for i, t in enumerate(sorted(set(past.home) | set(past.away)))}
        n = len(self.teams)
        h = past.home.map(self.teams).to_numpy()
        a = past.away.map(self.teams).to_numpy()
        x, y = past.hg.to_numpy(int), past.ag.to_numpy(int)
        w = np.exp(-self.xi * (as_of - past.kickoff).dt.days.to_numpy())
        fh = past.fh.to_numpy(float) if "fh" in past else np.zeros(len(past))
        fa = past.fa.to_numpy(float) if "fa" in past else np.zeros(len(past))
        # parameters: intercept, home advantage, rho, attack[n], defence[n], beta
        sd = np.r_[2.0, 1.0, 0.1, np.full(2 * n, self.prior_sd), 0.5]
        cells = [(x == i) & (y == j) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]]

        def objective(p):
            mu, home, rho = p[:3]
            att, dfn, beta = p[3:3 + n], p[3 + n:-1], p[-1]
            lam = np.exp(mu + home + att[h] - dfn[a] + beta * fh)
            nu = np.exp(mu + att[a] - dfn[h] + beta * fa)
            c00, c01, c10, c11 = cells
            tau = np.ones_like(lam)
            tau[c00] = 1 - lam[c00] * nu[c00] * rho
            tau[c01] = 1 + lam[c01] * rho
            tau[c10] = 1 + nu[c10] * rho
            tau[c11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)
            ll = w @ (x * np.log(lam) - lam + y * np.log(nu) - nu + np.log(tau))

            gl, gn, gr = x - lam, y - nu, np.zeros_like(lam)
            gl[c00] -= lam[c00] * nu[c00] * rho / tau[c00]
            gn[c00] -= lam[c00] * nu[c00] * rho / tau[c00]
            gr[c00] = -lam[c00] * nu[c00] / tau[c00]
            gl[c01] += lam[c01] * rho / tau[c01]
            gr[c01] = lam[c01] / tau[c01]
            gn[c10] += nu[c10] * rho / tau[c10]
            gr[c10] = nu[c10] / tau[c10]
            gr[c11] = -1 / tau[c11]
            gl, gn = w * gl, w * gn
            grad = np.r_[
                gl.sum() + gn.sum(), gl.sum(), w @ gr,
                np.bincount(h, gl, n) + np.bincount(a, gn, n),
                -np.bincount(a, gl, n) - np.bincount(h, gn, n),
                gl @ fh + gn @ fa,
            ]
            return -ll + 0.5 * np.sum((p / sd) ** 2), -grad + p / sd**2

        bounds = [(None, None)] * 2 + [(-0.2, 0.2)] + [(None, None)] * (2 * n + 1)
        res = minimize(objective, np.zeros(4 + 2 * n), jac=True, method="L-BFGS-B", bounds=bounds)
        self.map = res.x
        eps = 1e-5
        H = np.array([(objective(res.x + e)[1] - objective(res.x - e)[1]) / (2 * eps)
                      for e in np.eye(len(res.x)) * eps])
        cov = np.linalg.inv((H + H.T) / 2)
        self.samples = np.random.default_rng(0).multivariate_normal(
            res.x, (cov + cov.T) / 2, 400, check_valid="ignore")
        self.samples[:, 2] = np.clip(self.samples[:, 2], -0.2, 0.2)
        return self

    def rates(self, home, away, fh=0.0, fa=0.0):
        """Posterior samples of (home goal rate, away goal rate, rho)."""
        s, n = self.samples, len(self.teams)
        zero = np.zeros(len(s))  # unseen (promoted) teams sit at the prior mean
        att = lambda t: s[:, 3 + self.teams[t]] if t in self.teams else zero
        dfn = lambda t: s[:, 3 + n + self.teams[t]] if t in self.teams else zero
        lam = np.exp(s[:, 0] + s[:, 1] + att(home) - dfn(away) + s[:, -1] * fh)
        nu = np.exp(s[:, 0] + att(away) - dfn(home) + s[:, -1] * fa)
        return lam, nu, s[:, 2]

    def score_matrices(self, home, away, fh=0.0, fa=0.0):
        lam, nu, rho = self.rates(home, away, fh, fa)
        k = np.arange(MAX_GOALS + 1)
        m = poisson.pmf(k, lam[:, None])[:, :, None] * poisson.pmf(k, nu[:, None])[:, None, :]
        m[:, 0, 0] *= 1 - lam * nu * rho
        m[:, 0, 1] *= 1 + lam * rho
        m[:, 1, 0] *= 1 + nu * rho
        m[:, 1, 1] *= 1 - rho
        m = np.clip(m, 0, None)
        return m / m.sum((1, 2), keepdims=True)

    def predict(self, home, away, fh=0.0, fa=0.0):
        """Posterior mean probabilities of home win, draw, away win."""
        m = self.score_matrices(home, away, fh, fa).mean(0)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
