"""Run the pre-match and in-play models on simulated players. No real data; the output says nothing about real matches."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tennis_forecasting import elo, state_space  # noqa: E402
from tennis_forecasting.evaluation import auc, log_loss, paired_difference  # noqa: E402
from tennis_forecasting.inplay import InPlayModel  # noqa: E402
from tennis_forecasting.scoring import Fmt, State, advance  # noqa: E402

MU = 0.45


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def play(pa, pb, rng, fmt=Fmt()):
    """Simulate one match point by point: winner, serve points (won, played) of A and B, games of A and B."""
    st, won, played, games = State(server=int(rng.random() < 0.5)), [0, 0], [0, 0], [0, 0]
    while max(st.sets) < fmt.sets_to_win:
        s = st.server
        held = rng.random() < (pa if s == 0 else pb)
        played[s] += 1
        won[s] += held
        w = s if held else 1 - s
        new = advance(st, w, fmt)
        if new.games != st.games:
            games[w] += 1
        st = new
    return int(st.sets[1] > st.sets[0]), list(zip(won, played)), games


def main(n_players=40, n_matches=900, seed=1):
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 0.2, (n_players, 2))
    matches, ratings, p_state = [], state_space.Ratings(), []
    for day in range(n_matches):
        a, b = rng.choice(n_players, 2, replace=False)
        for x in (a, b):
            if x not in ratings.mean:
                ratings.add_player(x, day)
        p_state.append(ratings.win_probability(a, b, day, MU))
        w, serve, games = play(sigmoid(MU + ability[a, 0] - ability[b, 1]), sigmoid(MU + ability[b, 0] - ability[a, 1]), rng)
        matches.append(elo.Match(day, day + 0.5, a, b, w == 0))
        order = (a, b) if w == 0 else (b, a)
        ratings.update(day, *order, mu=MU, serve_points=serve if w == 0 else serve[::-1])
    y = np.array([m.a_won for m in matches], int)
    p_elo, late = np.array(elo.forecast(matches)), np.arange(n_matches) >= n_matches // 3
    p_state = np.array(p_state)
    print("Simulated matches, after a warm-up third")
    for name, p in (("Elo", p_elo), ("State-space", p_state)):
        print(f"  {name:12s} log loss {log_loss(p, y)[late].mean():.4f}   AUC {auc(p[late], y[late]):.3f}")
    d = paired_difference(p_state[late], p_elo[late], y[late], np.flatnonzero(late))
    print("  State-space minus Elo: %+.4f [%+.4f, %+.4f]" % d)

    m = InPlayModel(prior=0.60)
    print(f"In-play example\n  before the match       {m.win_probability():.3f}")
    m.observe_game(0, a_serve=(4, 1))
    print(f"  A holds to 15          {m.win_probability():.3f}")
    m.observe_game(0, b_serve=(2, 4))
    print(f"  A breaks               {m.win_probability():.3f}")


if __name__ == "__main__":
    main()
