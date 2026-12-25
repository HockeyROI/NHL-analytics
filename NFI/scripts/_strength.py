"""Strength state (skaters per team) second by second, counted from shifts.

The situation builders used to take the skater counts from the last shot
event's situation_code and carry them forward to the next shot. A penalty that
expired without a shot kept counting as PK/PP time, and a new penalty was not
counted until its first shot, so top penalty killers lost about 25% of their PK
minutes. Counting who is actually on the ice fixes both ends.

Cleaning, because shift charts are whole-second and line changes overlap:
  - with his goalie on the ice a team has at most 5 skaters, without him at
    most 6 (overlapping changes otherwise look like an extra man);
  - a count under 3 is a gap in the chart: keep the previous state;
  - a state lasting under MIN_RUN seconds is change noise: keep the previous.
"""
from __future__ import annotations

import numpy as np

MIN_RUN = 5      # seconds


def goalie_ids_for_count(goalie_ids, shots_goalie_col):
    """Everyone who is a goalie: the positions list plus anyone a shot was
    taken on (the list misses some 2020-21 goalies, who would otherwise count
    as an extra skater)."""
    seen = shots_goalie_col.dropna().astype(int).unique().tolist()
    return set(goalie_ids) | set(seen)


def _count(st, en, mask, n):
    d = np.zeros(n + 1, dtype=np.int64)
    np.add.at(d, st[mask], 1)
    np.add.at(d, en[mask], -1)
    return np.cumsum(d)[:n]


def strength_segments(st, en, is_home, is_away, is_goalie, game_end):
    """Piecewise-constant strength over [0, game_end).

    st, en: shift start/end in absolute seconds (all players, goalies too).
    Returns int arrays (seg_start, seg_end, home_skaters, away_skaters).
    """
    n = int(game_end)
    ok = en > st
    st = np.clip(st, 0, n)
    en = np.clip(en, 0, n)
    code = np.zeros(n, dtype=np.int64)
    bad = np.zeros(n, dtype=bool)
    for side, mult in ((is_home, 10), (is_away, 1)):
        sk = _count(st, en, ok & side & ~is_goalie, n)
        if (ok & side & is_goalie).any():
            cap = np.where(_count(st, en, ok & side & is_goalie, n) > 0, 5, 6)
        else:                                   # goalie shifts missing
            cap = 5
        bad |= sk < 3
        code += np.minimum(sk, cap) * mult
    code[bad] = -1

    cut = np.concatenate([[0], np.nonzero(np.diff(code))[0] + 1, [n]])
    segs = []                                   # [start, end, code]
    for a, b in zip(cut[:-1], cut[1:]):
        c = int(code[a])
        if c < 0 or b - a < MIN_RUN:
            c = segs[-1][2] if segs else 55
        if segs and segs[-1][2] == c:
            segs[-1][1] = b
        else:
            segs.append([a, b, c])
    s = np.array(segs, dtype=np.int64).reshape(-1, 3)
    return s[:, 0], s[:, 1], s[:, 2] // 10, s[:, 2] % 10
