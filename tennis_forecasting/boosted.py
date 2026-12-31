"""Gradient-boosted correction to a rating forecast (paper, Section 5.3).

The rating logit is the starting point, so the trees only learn corrections to it. Every match is used in both player
orders and the two forecasts are averaged, which makes the result exactly complementary. The feature set of the paper
(114 inputs) needs restricted data and is not included; any features can be passed in.
"""
import lightgbm as lgb
import numpy as np

DEFAULTS = dict(objective="binary", learning_rate=0.04, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.5,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=127, seed=3, num_threads=2, verbosity=-1)


def _both_orders(x_a, x_b, x_match):
    first = np.column_stack([x_a - x_b, x_a, x_b, x_match])
    second = np.column_stack([x_b - x_a, x_b, x_a, x_match])
    return first, second


def fit(x_a, x_b, x_match, base_logit, y, rounds=700, **params):
    """x_a, x_b: features of each player; x_match: features of the match; base_logit: rating forecast for player A."""
    x = np.vstack(_both_orders(x_a, x_b, x_match))
    data = lgb.Dataset(x, np.r_[y, 1 - np.asarray(y)], init_score=np.r_[base_logit, -np.asarray(base_logit)])
    return lgb.train({**DEFAULTS, **params}, data, rounds)


def predict(model, x_a, x_b, x_match, base_logit):
    first, second = _both_orders(x_a, x_b, x_match)
    z1 = model.predict(first, raw_score=True) + base_logit
    z2 = model.predict(second, raw_score=True) - base_logit
    return 0.5 * (1 / (1 + np.exp(-z1)) + 1 - 1 / (1 + np.exp(-z2)))
