import numpy as np
import pytest

from tennis_forecasting import boosted, combine, elo, state_space
from tennis_forecasting.inplay import InPlayModel, Params, _hold
from tennis_forecasting.scoring import Fmt, MatchModel, State, advance, match_prob, p_game, solve_serve_split


def test_hold_values_in_paper():
    assert round(100 * p_game(0.60), 1) == 73.6
    assert round(100 * p_game(0.65), 1) == 83.0
    assert _hold(np.array([0.6]))[0] == pytest.approx(p_game(0.60))


@pytest.mark.parametrize("fmt", [Fmt(), Fmt(5, "tb10"), Fmt(3, "adv"), Fmt(3, "mtb10", no_ad=True)])
def test_scoring_symmetry(fmt):
    assert match_prob(0.6, 0.6, fmt) == pytest.approx(0.5)
    assert match_prob(0.66, 0.61, fmt) == pytest.approx(1 - match_prob(0.61, 0.66, fmt))


def test_state_value_is_the_average_over_the_next_point():
    m = MatchModel(0.64, 0.60)
    for st in (State(), State((1, 0), (3, 4), (2, 3), 0), State((1, 1), (6, 6), (5, 6), 1), State((0, 1), (5, 5), (3, 3), 1)):
        w = m.pa if st.server == 0 else 1 - m.pb
        assert m.p_win(st) == pytest.approx(w * m.p_win(advance(st, 0, m)) + (1 - w) * m.p_win(advance(st, 1, m)))


def test_scoring_against_simulation():
    rng, fmt, n, wins = np.random.default_rng(0), Fmt(), 3000, 0
    for i in range(n):
        st = State(server=0)
        while max(st.sets) < 2:
            st = advance(st, int(rng.random() >= (0.65 if st.server == 0 else 0.38)), fmt)
        wins += st.sets[0] == 2
    p = MatchModel(0.65, 0.62, fmt).p_match(0)
    assert abs(wins / n - p) < 4 * np.sqrt(p * (1 - p) / n)


def test_serve_split_inversion():
    pa, pb = solve_serve_split(0.7, 0.62)
    assert match_prob(pa, pb) == pytest.approx(0.7, abs=1e-5) and (pa + pb) / 2 == pytest.approx(0.62)


def test_elo_uses_only_available_results():
    ms = [elo.Match(0, 2, "a", "b", True), elo.Match(1, 1.5, "a", "b", True), elo.Match(3, 4, "a", "b", True)]
    p = elo.forecast(ms)
    assert p[:2] == [0.5, 0.5] and p[2] > 0.5
    with pytest.raises(ValueError):
        elo.forecast([elo.Match(0, 0, "a", "b", True)])


def test_state_space():
    r = state_space.Ratings()
    r.add_player("a", 0)
    r.add_player("b", 0)
    assert r.win_probability("a", "b", 0) == pytest.approx(0.5, abs=1e-12)
    before = np.trace(r.cov["a"])
    r.update(1, "a", "b", serve_points=((50, 70), (38, 66)))
    assert r.win_probability("a", "b", 2) > 0.5 and np.trace(r.cov["a"]) < before
    assert r.win_probability("a", "b", 2) + r.win_probability("b", "a", 2) == pytest.approx(1, abs=1e-12)
    assert np.trace(r.state("a", 400)[1]) > np.trace(r.cov["a"])
    r.update(3, "b", "a", games=(12, 7))
    r.update(4, "b", "a")
    assert all(np.linalg.eigvalsh(r.cov[x]).min() > 0 for x in "ab")


def test_inplay_starts_at_the_prior_and_reduces_to_the_exact_engine():
    for prior in (0.15, 0.5, 0.83):
        v = np.mean([InPlayModel(prior, first_server=s).win_probability() for s in (0, 1)])
        assert v == pytest.approx(prior, abs=1e-8)
    m = InPlayModel(0.7, 0.62, Params(0, 0, 0, 0.5, 0, 0))
    pa, pb = solve_serve_split(0.7, 0.62)
    exact, st = MatchModel(pa, pb), [(0, (4, 2), (0, 0)), (1, (0, 0), (4, 1)), (0, (4, 0), (0, 0)), (0, (0, 0), (2, 4))]
    for w, a, b in st:
        m.observe_game(w, a, b)
    assert m.win_probability() == pytest.approx(exact.p_win(State((0, 0), (3, 1), (0, 0), 0)), abs=1e-5)


def test_inplay_symmetry_and_updating():
    a, b = InPlayModel(0.62, first_server=0), InPlayModel(0.38, first_server=1)
    for g, (won, lost) in enumerate([(4, 0), (4, 2), (4, 1), (4, 3), (4, 0), (4, 1), (4, 0)]):
        s = g % 2
        points = (won, lost) if s == 0 else (lost, won)
        a.observe_game(0, *((points, (0, 0)) if s == 0 else ((0, 0), points)))
        b.observe_game(1, *(((0, 0), points) if s == 0 else (points, (0, 0))))
        assert a.win_probability() == pytest.approx(1 - b.win_probability(), abs=1e-7)
    assert a.sets == [1, 0] and a.games == [1, 0] and a.win_probability() > 0.8
    quiet, strong = InPlayModel(0.5), InPlayModel(0.5)
    quiet.observe_game(0, (4, 2))
    strong.observe_game(0, (4, 0))
    assert strong.win_probability() > quiet.win_probability()


def test_combination():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, 20000)
    y = rng.random(20000) < 1 / (1 + np.exp(-z))
    good, poor = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-rng.normal(0, 1, 20000)))
    w, b = combine.fit_weights([good, poor], y)
    assert w[0] > 0.95 and b == pytest.approx(1, abs=0.1)
    p = combine.combine([[0.7], [0.6], [0.8]], *combine.PAPER_WEIGHTS["ITF"])
    assert p + combine.combine([[0.3], [0.4], [0.2]], *combine.PAPER_WEIGHTS["ITF"]) == pytest.approx(1)


def test_boosted_forecast_is_complementary():
    rng = np.random.default_rng(4)
    xa, xb, xm = rng.normal(size=(1500, 3)), rng.normal(size=(1500, 3)), rng.normal(size=(1500, 1))
    y = (rng.random(1500) < 1 / (1 + np.exp(-(xa - xb)[:, 0]))).astype(int)
    base = np.zeros(1500)
    m = boosted.fit(xa, xb, xm, base, y, rounds=30, min_data_in_leaf=50)
    p = boosted.predict(m, xa, xb, xm, base)
    assert np.allclose(p + boosted.predict(m, xb, xa, xm, -base), 1)
    assert np.corrcoef(p, (xa - xb)[:, 0])[0, 1] > 0.7
