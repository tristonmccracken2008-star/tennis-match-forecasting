"""Elo baseline (paper, Section 5.1).

The step size falls with experience, K = 250 / (n + 5) ** 0.4. A result changes the ratings only once it is
available, so a forecast never uses a match whose result was not yet known.
"""
import heapq
from dataclasses import dataclass


@dataclass(frozen=True)
class Match:
    day: float          # start of the match, in days
    available: float    # time the result could first be used, in days
    player_a: str
    player_b: str
    a_won: bool
    start_rating: float = 1500.0    # rating given to a player on debut; depends on the tier


def win_probability(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def step_size(n_matches, k0=250.0, offset=5.0, shape=0.4):
    return k0 / (n_matches + offset) ** shape


def forecast(matches):
    """Pre-match P(player_a wins) for each match. `matches` must be sorted by day."""
    rating, played, pending, out = {}, {}, [], []
    for i, m in enumerate(matches):
        if i and m.day < matches[i - 1].day:
            raise ValueError("matches must be sorted by day")
        if m.available <= m.day:
            raise ValueError("a result cannot be available before its match starts")
        while pending and pending[0][0] <= m.day:
            r = matches[heapq.heappop(pending)[1]]
            a, b = r.player_a, r.player_b
            err = float(r.a_won) - win_probability(rating[a], rating[b])
            rating[a] += step_size(played[a]) * err
            rating[b] -= step_size(played[b]) * err
            played[a] += 1
            played[b] += 1
        for p in (m.player_a, m.player_b):
            rating.setdefault(p, m.start_rating)
            played.setdefault(p, 0)
        out.append(win_probability(rating[m.player_a], rating[m.player_b]))
        heapq.heappush(pending, (m.available, i))
    return out
