"""Exact scoring engine: point -> game -> set -> match win probabilities for independent points.

Model (Barnett-Clarke / Klaassen-Magnus / Newton-Keller): every point is independent; the server wins a point
with a fixed probability that depends only on who serves.
    pa = P(A wins a point that A serves)      pb = P(B wins a point that B serves)

Usage
-----
    from tennis_forecasting.scoring import Fmt, MatchModel, State, solve_serve_split
    fmt = Fmt.for_event(tour="ATP", slam=False)          # best of 3, tiebreak 7 every set
    m = MatchModel(0.66, 0.62, fmt)
    m.p_match()                                           # from 0-0, A serving first
    s = State(sets=(1, 0), games=(3, 4), points=(2, 3), server=0)   # A serving at 30-40
    m.p_win(s)                                            # P(A wins match | state)
    m.leverage(s)                                         # P(win | A wins point) - P(win | A loses point)
    pa, pb = solve_serve_split(0.70, mean_serve=0.64, fmt=fmt)   # invert a pre-match probability

State conventions
-----------------
* ``points``: points won in the current game (or tiebreak) by (A, B), raw counts (0,1,2,3,4,...), not 15/30/40.
* ``games``: games in the current set; ``sets``: sets won.
* ``server``: 0 if A serves the NEXT point, 1 if B. In a tiebreak this is the server of the next tiebreak point
  (the engine recovers who served the tiebreak's first point from the point count).
* Tiebreak is entered automatically when ``games`` hits the format's tiebreak trigger (6-6, or 12-12 for the
  2019-21 Wimbledon final set), or immediately for a match tiebreak in lieu of the deciding set.

Exactness: deuce, tiebreak win-by-two, and advantage-set loops are solved in closed form; everything else is a
finite memoised recursion, so results are exact up to floating point. Server rotation between sets is exact:
the player who received in the last game of a set serves first in the next set; after a tiebreak, the player
who served first in the tiebreak receives first in the next set.

Formats (Fmt) and where they are used
-----------------------------------------------------------------------------------------------------------------
* ATP / WTA tour, ATP Challenger, WTA 125, ITF M/W, Olympics, Davis/BJK Cup singles, United Cup:
  best of 3, 7-point tiebreak at 6-6 in every set (incl. the final set).            -> Fmt(3, "tb7")
* Grand Slam men's singles: best of 5; since 2022 all four Slams play a 10-point tiebreak at 6-6 in the
  deciding set.                                                                     -> Fmt(5, "tb10")
* Grand Slam women's singles: best of 3, 10-point tiebreak at 6-6 in the 3rd set.  -> Fmt(3, "tb10")
* Historical: AO/RG/Wimbledon/Olympics advantage final set (pre-2019/2022)          -> final="adv"
  Wimbledon 2019-21 final set: 7-point tiebreak at 12-12                             -> final="tb7@12"
  AO 2019-21 final set: 10-point tiebreak at 6-6                                     -> final="tb10"
  US Open pre-2022: 7-point tiebreak in every set                                    -> final="tb7"
* Doubles on tour (and some ITF/junior/exhibition events): no-ad scoring and a 10-point match tiebreak in lieu
  of the 3rd set.                                                                   -> Fmt(3, "mtb10", no_ad=True)
* Next Gen ATP Finals-style short sets (first to 4, tiebreak at 3-3 or 4-4) via set_games / tb_at.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

__all__ = ["Fmt", "State", "MatchModel", "solve_serve_split", "p_game", "p_tiebreak", "match_prob"]


# --------------------------------------------------------------------------------------------------------------
# format
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fmt:
    best_of: int = 3
    final: str = "tb7"          # deciding-set rule: tb7 | tb10 | adv | tb7@12 | mtb10 (match tiebreak replaces set)
    no_ad: bool = False         # sudden-death point at deuce (doubles)
    set_games: int = 6          # games to win a set (6; Next Gen = 4)
    tb_target: int = 7          # tiebreak length in non-deciding sets

    @staticmethod
    def for_event(tour: str = "ATP", slam: bool = False, year: int = 2026, doubles: bool = False,
                  event: str = "") -> "Fmt":
        """Best-effort format lookup. tour in {ATP, WTA, CH, WCH, ITFM, ITFW}. event in {ausopen, frenchopen,
        wimbledon, usopen} lets historical Slam rules apply."""
        if doubles:
            return Fmt(3, "mtb10", no_ad=True)
        men = tour.upper() in ("ATP", "CH", "ITFM", "M")
        bo = 5 if (slam and men) else 3
        if not slam:
            return Fmt(bo, "tb7")
        ev = event.lower()
        if year >= 2022:
            return Fmt(bo, "tb10")
        if ev == "usopen":
            return Fmt(bo, "tb7")
        if ev == "wimbledon":
            return Fmt(bo, "tb7@12" if year >= 2019 else "adv")
        if ev == "ausopen":
            return Fmt(bo, "tb10" if year >= 2019 else "adv")
        if ev == "frenchopen":
            return Fmt(bo, "adv")       # RG adopted the final-set 10-point tiebreak in 2022
        return Fmt(bo, "tb7")

    @property
    def sets_to_win(self) -> int:
        return self.best_of // 2 + 1


@dataclass(frozen=True)
class State:
    sets: Tuple[int, int] = (0, 0)
    games: Tuple[int, int] = (0, 0)
    points: Tuple[int, int] = (0, 0)
    server: int = 0             # 0: A serves the next point, 1: B


# --------------------------------------------------------------------------------------------------------------
# primitive closed forms (exported for tests / quick use)
# --------------------------------------------------------------------------------------------------------------
def p_game(p: float, x: int = 0, y: int = 0, no_ad: bool = False) -> float:
    """P(server wins the game) from server points x, receiver points y; p = P(server wins a point)."""
    return _p_game(round(p, 12), x, y, no_ad)


@lru_cache(maxsize=200_000)
def _p_game(p: float, x: int, y: int, no_ad: bool) -> float:
    q = 1.0 - p
    if x >= 4 and x - y >= 2:
        return 1.0
    if y >= 4 and y - x >= 2:
        return 0.0
    if no_ad:
        if x >= 4 and x > y:
            return 1.0
        if y >= 4 and y > x:
            return 0.0
        if x == 3 and y == 3:
            return p
    elif x >= 3 and y >= 3:
        d = x - y
        deuce = p * p / (p * p + q * q) if p * p + q * q > 0 else 0.5
        if d == 0:
            return deuce
        if d == 1:
            return p + q * deuce
        if d == -1:
            return p * deuce
    return p * _p_game(p, x + 1, y, no_ad) + q * _p_game(p, x, y + 1, no_ad)


def _tb_server(first: int, k: int) -> int:
    """Server of tiebreak point k (0-based) when `first` (0/1) served point 0."""
    return first if ((k + 1) // 2) % 2 == 0 else 1 - first


def _tb_first_from_next(next_server: int, k: int) -> int:
    """Recover the tiebreak's first server from the server of point k."""
    return next_server if ((k + 1) // 2) % 2 == 0 else 1 - next_server


def p_tiebreak(pa: float, pb: float, first: int = 0, x: int = 0, y: int = 0, target: int = 7) -> float:
    """P(A wins a tiebreak to `target` (win by 2) from points (x, y), `first` served its first point."""
    return _p_tb(round(pa, 12), round(pb, 12), first, x, y, target)


@lru_cache(maxsize=200_000)
def _p_tb(pa: float, pb: float, first: int, x: int, y: int, target: int) -> float:
    if x >= target and x - y >= 2:
        return 1.0
    if y >= target and y - x >= 2:
        return 0.0
    if x == y and x >= target - 1:
        # two-point cycle: one point served by each player (order irrelevant)
        a, b = pa, 1.0 - pb          # P(A wins a point on A's / B's serve)
        win2, lose2 = a * b, (1 - a) * (1 - b)
        return win2 / (win2 + lose2) if win2 + lose2 > 0 else 0.5
    s = _tb_server(first, x + y)
    w = pa if s == 0 else 1.0 - pb   # P(A wins this point)
    return w * _p_tb(pa, pb, first, x + 1, y, target) + (1 - w) * _p_tb(pa, pb, first, x, y + 1, target)


# --------------------------------------------------------------------------------------------------------------
# full match model
# --------------------------------------------------------------------------------------------------------------
class MatchModel:
    """Exact iid match model for fixed (pa, pb) and format. Memoised per instance: build one per match."""

    def __init__(self, pa: float, pb: float, fmt: Fmt = Fmt()):
        eps = 1e-9
        self.pa = min(max(float(pa), eps), 1 - eps)
        self.pb = min(max(float(pb), eps), 1 - eps)
        self.fmt = fmt
        self._set_cache = {}
        self._match_cache = {}
        self.hA = p_game(self.pa, 0, 0, fmt.no_ad)     # P(A holds)
        self.hB = p_game(self.pb, 0, 0, fmt.no_ad)     # P(B holds)

    # ---- set rules -------------------------------------------------------------------------------------------
    def _set_rule(self, deciding: bool):
        """(tb_at_games, tb_target, advantage_set, match_tiebreak)."""
        f = self.fmt
        G = f.set_games
        if not deciding:
            return G, f.tb_target, False, False
        if f.final == "tb7":
            return G, 7, False, False
        if f.final == "tb10":
            return G, 10, False, False
        if f.final == "adv":
            return None, None, True, False
        if f.final == "tb7@12":
            return 12, 7, False, False
        if f.final == "mtb10":
            return 0, 10, False, True
        raise ValueError("unknown final-set rule %r" % f.final)

    def _set_vec(self, ga: int, gb: int, s: int, deciding: bool):
        """Distribution over (A wins set, next-set first server) from game score (ga, gb), s serves next game.
        Returns (P[A wins, A serves next set], P[A wins, B next], P[B wins, A next], P[B wins, B next])."""
        key = (ga, gb, s, deciding)
        c = self._set_cache.get(key)
        if c is not None:
            return c
        tb_at, tb_target, adv, mtb = self._set_rule(deciding)
        G = self.fmt.set_games
        if mtb:
            p = _p_tb(round(self.pa, 12), round(self.pb, 12), s, 0, 0, tb_target)
            r = self._vec_after_tb(p, s)
        elif (ga >= G and ga - gb >= 2) or (tb_at is not None and ga == tb_at + 1 and gb == tb_at):
            r = (1.0, 0.0, 0.0, 0.0) if s == 0 else (0.0, 1.0, 0.0, 0.0)
        elif (gb >= G and gb - ga >= 2) or (tb_at is not None and gb == tb_at + 1 and ga == tb_at):
            r = (0.0, 0.0, 1.0, 0.0) if s == 0 else (0.0, 0.0, 0.0, 1.0)
        elif tb_at is not None and ga == tb_at and gb == tb_at:
            p = _p_tb(round(self.pa, 12), round(self.pb, 12), s, 0, 0, tb_target)
            r = self._vec_after_tb(p, s)
        elif adv and ga == gb and ga >= G - 1:
            # two-game cycle back to the same server; both terminal states have `s` serving next
            h_s, h_o = (self.hA, self.hB) if s == 0 else (self.hB, self.hA)
            if s == 0:
                win2, lose2 = h_s * (1 - h_o), (1 - h_s) * h_o
            else:
                win2, lose2 = (1 - h_s) * h_o, h_s * (1 - h_o)
            pw = win2 / (win2 + lose2) if win2 + lose2 > 0 else 0.5
            r = (pw, 0.0, 1 - pw, 0.0) if s == 0 else (0.0, pw, 0.0, 1 - pw)
        else:
            g = self.hA if s == 0 else 1 - self.hB          # P(A wins this game)
            w = self._set_vec(ga + 1, gb, 1 - s, deciding)
            l = self._set_vec(ga, gb + 1, 1 - s, deciding)
            r = tuple(g * a + (1 - g) * b for a, b in zip(w, l))
        self._set_cache[key] = r
        return r

    @staticmethod
    def _vec_after_tb(p: float, first: int):
        nxt = 1 - first                                    # tiebreak first server receives first next set
        return (p, 0.0, 1 - p, 0.0) if nxt == 0 else (0.0, p, 0.0, 1 - p)

    def _match_from_set_start(self, sa: int, sb: int, s: int) -> float:
        n = self.fmt.sets_to_win
        if sa >= n:
            return 1.0
        if sb >= n:
            return 0.0
        key = (sa, sb, s)
        c = self._match_cache.get(key)
        if c is not None:
            return c
        deciding = sa == n - 1 and sb == n - 1
        v = self._set_vec(0, 0, s, deciding)
        r = self._combine(v, sa, sb)
        self._match_cache[key] = r
        return r

    def _combine(self, v, sa, sb) -> float:
        return (v[0] * self._match_from_set_start(sa + 1, sb, 0) + v[1] * self._match_from_set_start(sa + 1, sb, 1)
                + v[2] * self._match_from_set_start(sa, sb + 1, 0) + v[3] * self._match_from_set_start(sa, sb + 1, 1))

    # ---- public ----------------------------------------------------------------------------------------------
    def p_match(self, first_server: int = 0) -> float:
        return self._match_from_set_start(0, 0, first_server)

    def p_set(self, first_server: int = 0, deciding: bool = False) -> float:
        v = self._set_vec(0, 0, first_server, deciding)
        return v[0] + v[1]

    def in_tiebreak(self, st: State) -> bool:
        n = self.fmt.sets_to_win
        deciding = st.sets[0] == n - 1 and st.sets[1] == n - 1
        tb_at, _, _, mtb = self._set_rule(deciding)
        return mtb or (tb_at is not None and st.games[0] == tb_at and st.games[1] == tb_at)

    def valid(self, st: State) -> bool:
        """Reachable-state check (rejects score states that cannot occur)."""
        n = self.fmt.sets_to_win
        sa, sb = st.sets
        ga, gb = st.games
        x, y = st.points
        if min(sa, sb, ga, gb, x, y) < 0 or sa > n or sb > n or (sa == n and sb == n) or st.server not in (0, 1):
            return False
        if sa >= n or sb >= n:
            return True
        deciding = sa == n - 1 and sb == n - 1
        tb_at, tb_target, adv, mtb = self._set_rule(deciding)
        G = self.fmt.set_games
        if mtb:
            return ga == 0 and gb == 0 and not ((x >= tb_target or y >= tb_target) and abs(x - y) >= 2)
        if (ga >= G and ga - gb >= 2) or (gb >= G and gb - ga >= 2):
            return False                                  # finished set shown as current
        if tb_at is not None:
            if max(ga, gb) > tb_at + 1 or (ga > tb_at and gb >= tb_at) or (gb > tb_at and ga >= tb_at):
                return False
            if ga == tb_at and gb == tb_at:
                return not ((x >= tb_target or y >= tb_target) and abs(x - y) >= 2)
        elif max(ga, gb) > 60:
            return False
        if (x >= 4 and x - y >= 2) or (y >= 4 and y - x >= 2) or abs(x - y) > 4:
            return False
        if self.fmt.no_ad and (x > 4 or y > 4 or (x == 4 and y == 4)):
            return False
        return True

    def p_win(self, st: State) -> float:
        """P(A wins the match) from an arbitrary in-play state (call valid() first on unchecked input)."""
        n = self.fmt.sets_to_win
        sa, sb = st.sets
        if sa >= n:
            return 1.0
        if sb >= n:
            return 0.0
        ga, gb = st.games
        x, y = st.points
        s = st.server
        deciding = sa == n - 1 and sb == n - 1
        tb_at, tb_target, adv, mtb = self._set_rule(deciding)
        pa, pb = round(self.pa, 12), round(self.pb, 12)
        if mtb or (tb_at is not None and ga == tb_at and gb == tb_at):
            first = _tb_first_from_next(s, x + y)
            p = _p_tb(pa, pb, first, x, y, tb_target)
            v = self._vec_after_tb(p, first)
        else:
            if s == 0:
                g = _p_game(pa, x, y, self.fmt.no_ad)
            else:
                g = 1.0 - _p_game(pb, y, x, self.fmt.no_ad)
            w = self._set_vec(ga + 1, gb, 1 - s, deciding)
            l = self._set_vec(ga, gb + 1, 1 - s, deciding)
            v = tuple(g * a + (1 - g) * b for a, b in zip(w, l))
        return self._combine(v, sa, sb)

    def leverage(self, st: State) -> float:
        """Point importance: P(win | A wins next point) - P(win | A loses it). Exact."""
        return self.p_win(advance(st, 0, self)) - self.p_win(advance(st, 1, self))

    def p_set_win(self, st: State) -> float:
        """P(A wins the CURRENT set) from the state."""
        n = self.fmt.sets_to_win
        sa, sb = st.sets
        ga, gb = st.games
        x, y = st.points
        s = st.server
        deciding = sa == n - 1 and sb == n - 1
        tb_at, tb_target, adv, mtb = self._set_rule(deciding)
        pa, pb = round(self.pa, 12), round(self.pb, 12)
        if mtb or (tb_at is not None and ga == tb_at and gb == tb_at):
            return _p_tb(pa, pb, _tb_first_from_next(s, x + y), x, y, tb_target)
        g = _p_game(pa, x, y, self.fmt.no_ad) if s == 0 else 1.0 - _p_game(pb, y, x, self.fmt.no_ad)
        w = self._set_vec(ga + 1, gb, 1 - s, deciding)
        l = self._set_vec(ga, gb + 1, 1 - s, deciding)
        return g * (w[0] + w[1]) + (1 - g) * (l[0] + l[1])


# --------------------------------------------------------------------------------------------------------------
# state transition (also used by data parsers to replay a point sequence)
# --------------------------------------------------------------------------------------------------------------
def advance(st: State, winner: int, model_or_fmt) -> State:
    """Return the state after `winner` (0 = A, 1 = B) wins the next point."""
    fmt = model_or_fmt.fmt if isinstance(model_or_fmt, MatchModel) else model_or_fmt
    mm = model_or_fmt if isinstance(model_or_fmt, MatchModel) else MatchModel(0.6, 0.6, fmt)
    n = fmt.sets_to_win
    sa, sb = st.sets
    if sa >= n or sb >= n:
        return st
    ga, gb = st.games
    x, y = st.points
    s = st.server
    deciding = sa == n - 1 and sb == n - 1
    tb_at, tb_target, adv, mtb = mm._set_rule(deciding)
    x, y = (x + 1, y) if winner == 0 else (x, y + 1)
    if mtb or (tb_at is not None and ga == tb_at and gb == tb_at):
        k = st.points[0] + st.points[1]
        first = _tb_first_from_next(s, k)
        if (x >= tb_target and x - y >= 2) or (y >= tb_target and y - x >= 2):
            A = x > y
            nxt = 1 - first
            return State((sa + 1, sb) if A else (sa, sb + 1), (0, 0), (0, 0), nxt)
        return State((sa, sb), (ga, gb), (x, y), _tb_server(first, k + 1))
    # regular game: x, y are A's and B's points; translate to server/receiver
    sv, rc = (x, y) if s == 0 else (y, x)
    done = (sv >= 4 and sv - rc >= 2) or (rc >= 4 and rc - sv >= 2) or \
           (fmt.no_ad and ((sv >= 4 and sv > rc) or (rc >= 4 and rc > sv)))
    if not done:
        return State((sa, sb), (ga, gb), (x, y), s)
    ga2, gb2 = (ga + 1, gb) if x > y else (ga, gb + 1)
    G = fmt.set_games
    nxt = 1 - s
    setA = (ga2 >= G and ga2 - gb2 >= 2) or (tb_at is not None and ga2 == tb_at + 1 and gb2 == tb_at)
    setB = (gb2 >= G and gb2 - ga2 >= 2) or (tb_at is not None and gb2 == tb_at + 1 and ga2 == tb_at)
    if setA:
        return State((sa + 1, sb), (0, 0), (0, 0), nxt)
    if setB:
        return State((sa, sb + 1), (0, 0), (0, 0), nxt)
    return State((sa, sb), (ga2, gb2), (0, 0), nxt)


# --------------------------------------------------------------------------------------------------------------
# inversion: pre-match probability -> serve probabilities
# --------------------------------------------------------------------------------------------------------------
def match_prob(pa: float, pb: float, fmt: Fmt = Fmt(), first_server: Optional[int] = None) -> float:
    """Pre-match P(A wins). first_server None = average over the coin toss (exactly symmetric in practice)."""
    m = MatchModel(pa, pb, fmt)
    if first_server is None:
        return 0.5 * (m.p_match(0) + m.p_match(1))
    return m.p_match(first_server)


def solve_serve_split(win_prob: float, mean_serve: float = 0.64, fmt: Fmt = Fmt(), tol: float = 1e-7):
    """Find (pa, pb) with (pa + pb)/2 = mean_serve and match_prob(pa, pb) = win_prob (bisection on d = pa - pb).
    Common choice of mean_serve: tier/surface average of serve points won (ATP ~0.64, WTA ~0.56)."""
    win_prob = min(max(win_prob, 1e-6), 1 - 1e-6)
    lim = min(mean_serve, 1 - mean_serve) * 2 - 2e-6
    lo, hi = -lim, lim
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if match_prob(mean_serve + mid / 2, mean_serve - mid / 2, fmt) < win_prob:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    d = 0.5 * (lo + hi)
    return mean_serve + d / 2, mean_serve - d / 2


def logit(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))
