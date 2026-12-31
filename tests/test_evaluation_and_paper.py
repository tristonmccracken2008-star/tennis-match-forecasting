import csv
import math
from pathlib import Path

import numpy as np
import pytest

from tennis_forecasting import costs, evaluation as ev

RESULTS = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def test_scores():
    assert ev.log_loss([0.7, 0.7], [1, 0]) == pytest.approx([0.357, 1.204], abs=5e-4)
    assert ev.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    z = np.random.default_rng(0).normal(size=40000)
    y = np.random.default_rng(1).random(40000) < 1 / (1 + np.exp(-z))
    assert ev.calibration_slope(1 / (1 + np.exp(-z)), y) == pytest.approx((1, 0), abs=0.05)


def test_cluster_bootstrap_is_wider_when_values_repeat_within_clusters():
    x = np.random.default_rng(2).normal(size=200)
    single, repeated = ev.cluster_bootstrap(x, range(200)), ev.cluster_bootstrap(np.repeat(x, 5), np.repeat(range(200), 5))
    naive = ev.cluster_bootstrap(np.repeat(x, 5), range(1000))
    assert repeated == pytest.approx(single) and naive[2] - naive[1] < 0.6 * (repeated[2] - repeated[1])


def test_holm_and_weights():
    assert ev.holm([0.01, 0.04, 0.03]).tolist() == [True, False, False]
    assert ev.holm([0.01, 0.02, 0.03]).tolist() == [True, True, True]
    w = ev.completeness_weights(["x"] * 4 + ["y"] * 2, [1, 1, 0, 0, 1, 1])
    assert w.tolist() == [2, 2, 0, 0, 1, 1]


def test_break_even_table_in_paper():
    paper = [(50, 1, 2.25, .0010), (50, 2, 2.75, .0015), (50, 4, 3.75, .0028), (30, 1, 1.98, .0009), (30, 2, 2.50, .0015),
             (30, 4, 3.52, .0029), (10, 1, 1.16, .0007), (10, 2, 1.69, .0015), (10, 4, 2.74, .0039)]
    for mid, spread, edge, gain in paper:
        d = costs.break_even_edge(mid / 100, spread / 100)
        assert 100 * d == pytest.approx(edge, abs=0.0051)
        assert costs.log_loss_gain(mid / 100 + d, mid / 100) == pytest.approx(gain, abs=5.1e-5)
        q, ask = mid / 100 + d, (mid + spread / 2) / 100
        assert q * costs.net_return(1, ask) + (1 - q) * costs.net_return(0, ask) == pytest.approx(0, abs=1e-12)


def test_other_calculations_in_paper():
    assert costs.matches_needed(0.01) == pytest.approx(15500, rel=0.005)
    assert costs.matches_needed(0.02) == pytest.approx(3900, rel=0.01)
    profit, share = costs.profit_bound(0.0001, 0.02)
    assert profit == pytest.approx(0.000625) and share == pytest.approx(0.125)
    assert math.isclose(2.61 - 1.17 - 1.62 - 1.09, -1.28, abs_tol=0.015)


def test_headline_percentages_follow_from_the_table():
    r = {x["model"]: x for x in table("prematch_models.csv")}
    for key, change in (("log_loss_jan_jun_2026", 7.3), ("log_loss_jul_oct_2026", 5.5)):
        a, b = float(r["Elo"][key]), float(r["Final combination"][key])
        assert 100 * (a - b) / a == pytest.approx(change, abs=0.05)


def test_intervals_contain_estimates():
    for name, cols in (("model_vs_market.csv", [("difference", "lo", "hi")]), ("delayed_price_adjustment.csv", [("coefficient", "lo", "hi")]),
                       ("qualifying_results_effect.csv", [("change_1", "lo_1", "hi_1"), ("change_2", "lo_2", "hi_2")])):
        for x in table(name):
            for m, lo, hi in cols:
                assert float(x[lo]) <= float(x[m]) <= float(x[hi])
