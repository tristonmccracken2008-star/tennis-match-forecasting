"""Weighted combination of forecasts on the logit scale (paper, Equation 11 and Table 5)."""
import numpy as np
from scipy.optimize import minimize

# Order: boosted, boosted + stacked rating, open-data model. ATP and WTA use the boosted forecast alone.
PAPER_WEIGHTS = {"Challenger / WTA 125": ((0.40, 0.32, 0.28), 1.03), "ITF": ((0.51, 0.19, 0.30), 1.05),
                 "ATP / WTA": ((1.0, 0.0, 0.0), 1.0)}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def combine(forecasts, weights, scale=1.0):
    """forecasts: array (models, matches). The weights must sum to one."""
    weights = np.asarray(weights, float)
    if abs(weights.sum() - 1) > 1e-9:
        raise ValueError("weights must sum to one")
    return 1 / (1 + np.exp(-scale * (weights @ logit(np.asarray(forecasts)))))


def fit_weights(forecasts, y):
    """Non-negative weights that sum to one, and a scale, that minimise log loss. Fit on earlier matches only."""
    z, y = logit(np.asarray(forecasts)), np.asarray(y, float)
    k = len(z)

    def loss(t):
        eta = t[0] * (t[1:] @ z)
        return np.mean(np.logaddexp(0, eta) - y * eta)

    start = np.r_[1.0, np.full(k, 1 / k)]
    fit = minimize(loss, start, method="SLSQP", bounds=[(0.3, 3)] + [(0, 1)] * k,
                   constraints=[dict(type="eq", fun=lambda t: t[1:].sum() - 1)], options=dict(ftol=1e-12, maxiter=500))
    return fit.x[1:] / fit.x[1:].sum(), fit.x[0]
