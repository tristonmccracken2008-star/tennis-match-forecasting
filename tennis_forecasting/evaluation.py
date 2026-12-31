"""Forecast evaluation (paper, Section 4): proper scores, clustered intervals and multiple-testing control."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def log_loss(p, y, eps=1e-6):
    """Loss of each forecast; take the mean to score a model. Lower is better."""
    p, y = np.clip(np.asarray(p, float), eps, 1 - eps), np.asarray(y)
    return -np.where(y == 1, np.log(p), np.log(1 - p))


def auc(p, y):
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    return (rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def calibration_slope(p, y):
    """Slope and intercept of a logistic regression of the outcome on the forecast logit. Ideal: 1 and 0."""
    p, y = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6), np.asarray(y, float)
    z = np.log(p / (1 - p))
    f = minimize(lambda t: np.mean(np.logaddexp(0, t[0] * z + t[1]) - y * (t[0] * z + t[1])), (1.0, 0.0))
    return f.x[0], f.x[1]


def cluster_bootstrap(values, clusters, weights=None, draws=2000, level=0.95, seed=7):
    """Mean of `values` with a percentile interval that resamples whole clusters (days or matches)."""
    values = np.asarray(values, float)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, float)
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    top, bottom = np.bincount(idx, w * values), np.bincount(idx, w)
    k = len(top)
    counts = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), draws)
    boot = (counts @ top) / (counts @ bottom)
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return top.sum() / bottom.sum(), lo, hi


def paired_difference(p_model, p_other, y, clusters, **kw):
    """Mean log loss of the model minus the other forecast on the same matches. Negative favours the model."""
    return cluster_bootstrap(log_loss(p_model, y) - log_loss(p_other, y), clusters, **kw)


def holm(p_values, alpha=0.05):
    """Holm step-down procedure. Returns a True/False rejection for each hypothesis."""
    p = np.asarray(p_values, float)
    reject = np.zeros(len(p), bool)
    for k, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (len(p) - k):
            break
        reject[i] = True
    return reject


def completeness_weights(group, usable):
    """Weight of each usable match: matches in its group divided by usable matches in its group (paper, Equation 1).

    Groups in the paper are month, tier, number of sets and whether there was a tiebreak. Unusable matches get zero.
    """
    _, idx = np.unique(np.asarray(group), return_inverse=True)
    usable = np.asarray(usable, bool)
    total, good = np.bincount(idx), np.bincount(idx, usable)
    return np.where(usable, total[idx] / np.maximum(good[idx], 1), 0.0)
