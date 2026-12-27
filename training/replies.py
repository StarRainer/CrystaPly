"""Map each decision to the next player's first decision before filtering."""

import numpy as np


def reply_indices(games, ends_turn, keep, offset):
    """Return global training row indices or -1 for absent replies.

    Both actions of a compound turn refer to the same opponent decision.
    An omitted decision masks the loss. It never advances the label to a
    later turn or across a game, shard or train/validation boundary.
    """
    ends = np.flatnonzero(ends_turn)
    n = len(games)
    if len(ends_turn) != n or not len(ends) or ends[-1] != n - 1:
        raise ValueError("Expected a complete final turn")
    if np.any((games[1:] != games[:-1]) & ~ends_turn[:-1]):
        raise ValueError("Game boundary inside a turn")
    rows = np.arange(n, dtype=np.int64)
    next_row = ends[np.searchsorted(ends, rows)] + 1
    valid = (next_row < n) & (games[next_row.clip(max=n - 1)] == games)
    destinations = np.full(n, -1, dtype=np.int64)
    if keep is None:
        destinations[:] = rows + offset
    else:
        destinations[keep] = np.arange(keep.sum()) + offset
    reply = np.full(n, -1, dtype=np.int64)
    reply[valid] = destinations[next_row[valid]]
    return reply
