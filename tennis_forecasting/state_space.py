"""State-space serve and return ratings (paper, Section 5.2).

Each player has a serve ability s and a return ability r on the logit scale of a point, with a 2x2 covariance:

    logit P(A wins a point on A's serve) = mu + s_A - r_B

Uncertainty grows with time away from play. After a match the ratings are updated with the best evidence there is:
serve points, otherwise the game score, and the bare result where neither is recorded. Covariance between the two
players is dropped after each update. The defaults are illustrative starting values, not the fitted parameters.
"""
import math
from dataclasses import dataclass

import numpy as np

from .scoring import Fmt, match_prob


@dataclass(frozen=True)
class Params:
    drift: float = 4e-5         # variance added per day
    drift_corr: float = 0.6     # correlation of the serve and return drift
    prior_var: float = 0.06     # debut variance of s and of r
    prior_corr: float = 0.5
    points_noise: float = 0.25  # day-to-day noise of a serve-point observation
    games_scale: float = 3.0    # logit share of games per unit of overall strength
    games_noise: float = 0.25
    result_scale: float = 7.0   # match logit per unit of overall strength
    max_gap: float = 730.0      # days


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class Ratings:
    def __init__(self, params=Params()):
        self.params = params
        self.mean, self.cov, self.last_day = {}, {}, {}

    def add_player(self, name, day, strength=0.0):
        """`strength` is the prior mean of s + r, for example the average debut level of the tier."""
        p = self.params
        self.mean[name] = np.array([strength / 2, strength / 2])
        self.cov[name] = p.prior_var * np.array([[1.0, p.prior_corr], [p.prior_corr, 1.0]])
        self.last_day[name] = day

    def state(self, name, day):
        """Mean and covariance at `day`, before anything that happens on that day."""
        p = self.params
        gap = min(max(day - self.last_day[name], 0.0), p.max_gap)
        return self.mean[name], self.cov[name] + gap * p.drift * np.array([[1.0, p.drift_corr], [p.drift_corr, 1.0]])

    def _advance(self, name, day):
        self.mean[name], self.cov[name] = self.state(name, day)
        self.last_day[name] = max(day, self.last_day[name])

    def _update(self, a, b, h_a, h_b, gain_mean, gain_cov):
        for name, h in ((a, h_a), (b, h_b)):
            g = self.cov[name] @ h
            self.mean[name] = self.mean[name] + g * gain_mean
            self.cov[name] = self.cov[name] - np.outer(g, g) * gain_cov

    def _linear(self, a, b, h_a, h_b, obs, var):
        """Kalman update for obs ~ N(h_a . x_a + h_b . x_b, var)."""
        s = h_a @ self.cov[a] @ h_a + h_b @ self.cov[b] @ h_b + var
        err = obs - (h_a @ self.mean[a] + h_b @ self.mean[b])
        self._update(a, b, h_a, h_b, err / s, 1.0 / s)

    def update(self, day, winner, loser, mu=0.4, serve_points=None, games=None, retired=False):
        """Record one match. mu: average serve level (logit) of the tier, gender and surface.

        serve_points: ((won, played) on the winner's serve, (won, played) on the loser's serve)
        games: (games won by the winner, games won by the loser)
        """
        p = self.params
        self._advance(winner, day)
        self._advance(loser, day)
        serve, ret = np.array([1.0, 0.0]), np.array([0.0, 1.0])
        if serve_points and min(serve_points[0][1], serve_points[1][1]) >= 10:
            for (sv, rc), (won, n) in zip(((winner, loser), (loser, winner)), serve_points):
                q = _sigmoid(mu + self.mean[sv][0] - self.mean[rc][1])
                obs = math.log((won + 0.5) / (n - won + 0.5)) - mu
                self._linear(sv, rc, serve, -ret, obs, 1.0 / (n * q * (1 - q)) + p.points_noise ** 2)
            return
        if games and sum(games) >= 6:
            h = p.games_scale * np.ones(2)
            q = _sigmoid(h @ (self.mean[winner] - self.mean[loser]))
            obs = math.log((games[0] + 0.5) / (games[1] + 0.5))
            self._linear(winner, loser, h, -h, obs, 1.0 / (sum(games) * q * (1 - q)) + p.games_noise ** 2)
        if not retired:                                     # approximate logistic update on the result
            h = p.result_scale * np.ones(2)
            m = h @ (self.mean[winner] - self.mean[loser])
            v = h @ (self.cov[winner] + self.cov[loser]) @ h
            q = _sigmoid(m / math.sqrt(1.0 + 0.3927 * v))
            info = q * (1 - q)
            self._update(winner, loser, h, -h, (1 - q) / (1 + info * v), info / (1 + info * v))

    def _one_sided(self, a, b, day, mu, fmt):
        (ma, ca), (mb, cb) = self.state(a, day), self.state(b, day)
        mean = np.array([mu + ma[0] - mb[1], mu + mb[0] - ma[1]])          # logits of A's and B's serve points
        cross = -ca[0, 1] - cb[0, 1]
        chol = np.linalg.cholesky(np.array([[ca[0, 0] + cb[1, 1], cross], [cross, cb[0, 0] + ca[1, 1]]]))
        nodes = ((-math.sqrt(3), 1 / 6), (0.0, 2 / 3), (math.sqrt(3), 1 / 6))
        total = 0.0
        for x, wx in nodes:
            for y, wy in nodes:
                za, zb = mean + chol @ np.array([x, y])
                total += wx * wy * match_prob(_sigmoid(za), _sigmoid(zb), fmt)
        return total

    def win_probability(self, a, b, day, mu=0.4, fmt=Fmt()):
        """P(A beats B), averaged over the uncertainty in both ratings.

        The integration nodes depend slightly on the order of the players. Averaging both orders makes the forecast
        exactly complementary. Without this, a tiny asymmetry can reveal the winner when data list the winner first.
        """
        return 0.5 * (self._one_sided(a, b, day, mu, fmt) + 1.0 - self._one_sided(b, a, day, mu, fmt))
