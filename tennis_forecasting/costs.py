"""How much accuracy a trade would need (paper, Section 10). Prices and results are in dollars per one-dollar contract.

These are textbook calculations about costs and sample size. They are not trading rules.
"""
import math
from statistics import NormalDist

FEE_RATE = 0.07     # Kalshi taker fee used in the study, before rounding


def fee(ask, rate=FEE_RATE):
    return rate * ask * (1 - ask)


def net_return(outcome, ask, rate=FEE_RATE):
    """Net result of buying at the ask and holding to settlement (Equation 5)."""
    return outcome - ask - fee(ask, rate)


def break_even_edge(mid, spread, rate=FEE_RATE):
    """How far the true probability must be above the midpoint for zero expected profit (Equation 22)."""
    return spread / 2 + fee(mid + spread / 2, rate)


def log_loss_gain(q, p):
    """Expected log-loss gain of the true probability q over a forecast p: the Bernoulli KL divergence (Equation 23)."""
    return q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))


def profit_bound(gain, cost):
    """Upper bounds, given the ideal combination's log-loss gain and a minimum cost: profit per match, share traded."""
    return gain / (8 * cost), min(1.0, gain / (2 * cost ** 2))


def matches_needed(edge, win_probability=0.5, alpha=0.05, power=0.80):
    """Independent matches needed to detect an average net edge with a one-sided test (Equation 27)."""
    z = NormalDist().inv_cdf
    return (z(1 - alpha) + z(power)) ** 2 * win_probability * (1 - win_probability) / edge ** 2
