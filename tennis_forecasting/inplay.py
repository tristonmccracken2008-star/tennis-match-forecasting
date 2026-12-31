"""In-play forecast for a best-of-three match (paper, Section 7).

In set k the players win points on serve with probability m + d_k / 2 (player A) and m - d_k / 2 (player B), where

    m   = m0 + sigma_m * z_m
    d_k = d0 + sigma_u * z_u + sigma_f * f_k + kappa_k * L_k

z_m is uncertainty about the serve level, z_u about the gap in ability, f_k is form that carries over between sets,
and L_k is +1 or -1 for the winner of the previous set. The model keeps 5 x 9 x 11 = 495 weighted possibilities.
d0 is chosen so that the forecast before the first point equals the pre-match forecast. After each game the weights
are multiplied by the probability of the points played. The score is not counted as a second observation.

This is a readable version of the model. The results in the paper came from a faster C program with fitted parameters
for each tier. The defaults here are illustrative and are not the fitted values.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Params:
    sigma_m: float = 0.03
    sigma_u: float = 0.03
    sigma_f: float = 0.07
    rho: float = 0.5        # correlation of form between consecutive sets
    kappa_2: float = 0.02   # shift in set 2 toward the winner of set 1
    kappa_3: float = 0.0


def _hold(p):
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * (p * q) ** 3 * p * p / (p * p + q * q)


def _tiebreak(pa, pb, first, target):
    """P(A wins a tiebreak) for arrays of serve probabilities; `first` serves the first point."""
    a, b = pa, 1 - pb                                       # P(A wins a point on A's serve, on B's serve)
    level = a * b / (a * b + (1 - a) * (1 - b))             # from any level score at target - 1 or later
    memo = {}

    def value(x, y):
        if x >= target and x - y >= 2:
            return 1.0
        if y >= target and y - x >= 2:
            return 0.0
        if x == y and x >= target - 1:
            return level
        if (x, y) not in memo:
            a_serves = (first == 0) == (((x + y + 1) // 2) % 2 == 0)
            w = a if a_serves else b
            memo[x, y] = w * value(x + 1, y) + (1 - w) * value(x, y + 1)
        return memo[x, y]

    return value(0, 0)


def _set_outcomes(pa, pb, ga, gb, server, target):
    """Probabilities of (set winner, first server of the next set) from a score at the start of a game."""
    hold_a, hold_b = _hold(pa), _hold(pb)
    memo = {}

    def value(x, y, s):
        if (x >= 6 and x - y >= 2) or (y >= 6 and y - x >= 2):
            return {(0 if x > y else 1, s): np.ones_like(pa)}
        if (x, y, s) not in memo:
            if x == 6 and y == 6:
                p = _tiebreak(pa, pb, s, target)
                memo[x, y, s] = {(0, 1 - s): p, (1, 1 - s): 1 - p}
            else:
                p, out = (hold_a if s == 0 else 1 - hold_b), {}
                for w, branch in ((p, value(x + 1, y, 1 - s)), (1 - p, value(x, y + 1, 1 - s))):
                    for k, v in branch.items():
                        out[k] = out.get(k, 0) + w * v
                memo[x, y, s] = out
        return memo[x, y, s]

    return value(ga, gb, server)


class InPlayModel:
    """Forecasts are for player A at the start of each game. Call `observe_game` after every game."""

    def __init__(self, prior, mean_serve=0.62, params=Params(), first_server=0, final_tiebreak=7):
        self.params, self.m0, self.final_tiebreak = params, mean_serve, final_tiebreak
        zm, wm = np.polynomial.hermite_e.hermegauss(5)
        zu, wu = np.polynomial.hermite_e.hermegauss(9)
        f = np.linspace(-3.2, 3.2, 11)
        step = np.exp(-0.5 * (f[None] - params.rho * f[:, None]) ** 2 / (1 - params.rho ** 2))
        self.step = step / step.sum(1, keepdims=True)       # transition of form from one set to the next
        wf = np.exp(-0.5 * f ** 2)
        for _ in range(300):
            wf = wf @ self.step
            wf /= wf.sum()
        self.z = [g.ravel() for g in np.meshgrid(zm, zu, f, indexing="ij")]
        self.weights = np.einsum("i,j,k->ijk", wm / wm.sum(), wu / wu.sum(), wf).ravel()
        self.sets, self.games, self.server, self.last_winner = [0, 0], [0, 0], first_server, None
        self.d0 = 0.0
        self.d0 = self._solve(prior)

    def _solve(self, prior):
        def gap(d0):
            self.d0 = d0
            return np.mean([self.weights @ self._value(0, 0, 0, 0, s, None) for s in (0, 1)]) - prior
        return brentq(gap, -0.9, 0.9, xtol=1e-10)

    def _serve_probabilities(self, set_no, last_winner):
        p, (zm, zu, f) = self.params, self.z
        kappa = {1: 0.0, 2: p.kappa_2, 3: p.kappa_3}[set_no]
        shift = 0.0 if last_winner is None else kappa * (1 if last_winner == 0 else -1)
        m = self.m0 + p.sigma_m * zm
        d = self.d0 + shift + p.sigma_u * zu + p.sigma_f * f
        return np.clip(m + d / 2, 0.301, 0.919), np.clip(m - d / 2, 0.301, 0.919)

    def _expect_next_set(self, v):
        """Expected value over next set's form, seen from this set's form."""
        return (v.reshape(-1, 11) @ self.step.T).ravel()

    def _value(self, sa, sb, ga, gb, server, last_winner):
        """P(A wins the match) at each of the 495 possibilities."""
        set_no = sa + sb + 1
        pa, pb = self._serve_probabilities(set_no, last_winner)
        total = np.zeros_like(pa)
        target = self.final_tiebreak if set_no == 3 else 7
        for (winner, nxt), prob in _set_outcomes(pa, pb, ga, gb, server, target).items():
            a, b = sa + (winner == 0), sb + (winner == 1)
            if a == 2:
                total += prob
            elif b < 2:
                total += prob * self._expect_next_set(self._value(a, b, 0, 0, nxt, winner))
        return total

    @property
    def finished(self):
        return max(self.sets) == 2

    def win_probability(self):
        if self.finished:
            return float(self.sets[0] == 2)
        return float(self.weights @ self._value(*self.sets, *self.games, self.server, self.last_winner))

    def observe_game(self, winner, a_serve=(0, 0), b_serve=(0, 0)):
        """winner: 0 for A, 1 for B. a_serve and b_serve: (points won, points lost) by the server on each serve.

        In a tiebreak both players serve, so both pairs are filled in.
        """
        if self.finished:
            raise ValueError("the match is over")
        pa, pb = self._serve_probabilities(sum(self.sets) + 1, self.last_winner)
        logw = np.log(self.weights) + a_serve[0] * np.log(pa) + a_serve[1] * np.log(1 - pa) \
            + b_serve[0] * np.log(pb) + b_serve[1] * np.log(1 - pb)
        w = np.exp(logw - logw.max())
        self.weights = w / w.sum()
        self.games[winner] += 1
        self.server = 1 - self.server           # after a tiebreak this is the player who received first
        x, y = self.games
        if (max(x, y) >= 6 and abs(x - y) >= 2) or max(x, y) == 7:
            self.sets[winner] += 1
            self.games, self.last_winner = [0, 0], winner
            self.weights = (self.weights.reshape(-1, 11) @ self.step).ravel()
