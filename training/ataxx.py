"""Replay complete Ataxx games independently before exposing learning targets."""

import struct
from functools import cache
from pathlib import Path

from games.ataxx.verify import Board, JUMPS, SIDE, index

from .generate import EXTENDED, MAGIC, cache_identity, read_shard
from .publish import cache_writer
from .targets import SEARCH, PackedTarget, Proof, Target, policy_weights, read_policy

GAME = struct.Struct("<QHB")
TURN = struct.Struct("<HH")
ENTRY = struct.Struct("<HI")
PAD = 17 * 49
# Each jump uses one friendly stone and one empty destination. At most 24
# squares belong to the smaller group. Each destination adds at most one clone.
MAX_ACTIONS = 24 * 17


def ends_turn(planes):
    """Every Ataxx decision hands control to the other player."""
    import numpy as np

    return np.ones(len(planes), dtype=bool)


@cache
def symmetry_tables():
    """Use the same order of rotations and reflection as Rust."""
    import numpy as np

    board = np.arange(49).reshape(SIDE, SIDE)
    inverse = np.stack(
        [np.rot90(b, -k).reshape(-1) for b in (board, board[:, ::-1]) for k in range(4)]
    )
    mapping = np.full((8, PAD + 1, 1), 18 * 49, dtype=np.int64)
    for t, transform in enumerate(np.argsort(inverse, axis=1)):
        mapping[t, :49, 0] = transform
        for src, row in enumerate(JUMPS):
            for dst, action in row.items():
                mapping[t, action, 0] = index(int(transform[src]), int(transform[dst]))
    return inverse, mapping


def _entries(data):
    return zip(*ENTRY.iter_unpack(data), strict=True)


def turns(path, *, compact=False, dataset_id=None, ordered=False):
    """Replay every decision, including unlabeled moves needed for circular bans."""
    raw = read_shard(path, dataset_id)
    extended = raw[:8] == EXTENDED["ataxx"]
    if not extended and raw[:8] != MAGIC["ataxx"]:
        raise ValueError("Unknown Ataxx shard")
    offset = 8
    seen = set()

    def read(fmt):
        nonlocal offset
        if offset + fmt.size > len(raw):
            raise ValueError("Incomplete Ataxx game")
        result = fmt.unpack_from(raw, offset)
        offset += fmt.size
        return result

    while offset < len(raw):
        game, plies, black = read(GAME)
        if game in seen or game >= 2**63 or not 1 <= plies <= 401 or black > 2:
            raise ValueError("Duplicate game ID or invalid Ataxx header")
        seen.add(game)
        board = Board()
        previous = None
        for ply in range(plies):
            white = ply % 2
            if board.outcome is not None:
                raise ValueError("Ataxx moves after termination")
            moves = board.moves
            played, count = read(TURN)
            if played not in moves:
                raise ValueError("Illegal Ataxx action")
            target = None
            if count:
                if count != len(moves):
                    raise ValueError("Incomplete Ataxx policy")
                start = offset
                metadata = read(SEARCH)
                label = None
                if extended:
                    label, offset = read_policy(raw, offset, count)
                end = offset + count * ENTRY.size
                if end > len(raw):
                    raise ValueError("Incomplete Ataxx game")
                ids, visits = _entries(raw[offset:end])
                offset = end
                if ordered and ids != tuple(moves):
                    raise ValueError("Unexpected Ataxx action order")
                if set(ids) != moves.keys() or not visits[ids.index(played)]:
                    raise ValueError("Invalid legal mask or unvisited Ataxx action")
                outcome = (2 - black if white else black) / 2
                target = Target.from_search(
                    ids, visits, outcome, played, metadata, label
                )
                # Ataxx follows the search recommendation even in a proven loss.
                if target.proof == Proof.LOSS and played != target.best_action:
                    raise ValueError(
                        "Ataxx move disagrees with the proven loss recommendation"
                    )
                if previous is not None:
                    target.check_after(previous, same_player=False)
                if ply + 1 == plies:
                    target.check_terminal(require_win_proof=True)
                previous = target
                if compact:
                    target = PackedTarget(
                        raw[start:offset],
                        outcome,
                        target.proof,
                        played,
                        count,
                        _entries,
                        extended,
                    )
            elif previous is not None:
                raise ValueError("Missing policy after the random opening")
            yield game, ply, played, board.planes, target
            board.advance(played)
        if board.outcome != (2 - black if plies % 2 else black):
            raise ValueError("Incorrect or premature Ataxx result")


def samples(path):
    """Yield game, current board planes and the full training target."""
    yield from _samples(turns(path))


def _samples(replay):
    for game, _, _, planes, target in replay:
        if target is not None:
            yield game, planes, target


def records(path):
    """Project complete evidence to compact training rows."""
    yield from _records(samples(path))


def _records(rows):
    for game, planes, target in rows:
        yield game, planes, target.outcome, target.actions, target.policy_counts


def make_cache(path):
    import numpy as np

    path = Path(path)
    cache, dataset_id = cache_identity(path, "ataxx")
    if cache.exists() and cache.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return cache
    games, planes, outcome, ids, counts = [], [], [], bytearray(), bytearray()
    rows = _samples(turns(path, dataset_id=dataset_id))
    for game, features_, result, actions, visits in _records(rows):
        games.append(game)
        planes.append(features_)
        outcome.append(result)
        pad = MAX_ACTIONS - len(actions)
        ids.extend(struct.pack(f"<{MAX_ACTIONS}H", *actions, *([PAD] * pad)))
        counts.extend(struct.pack(f"<{MAX_ACTIONS}I", *visits, *([0] * pad)))
    if not games:
        raise ValueError("Empty Ataxx training set")
    visits = np.frombuffer(counts, dtype="<u4").reshape(-1, MAX_ACTIONS)
    with cache_writer(cache) as f:
        np.savez(
            f,
            games=np.array(games, dtype=np.int64),
            planes=np.array(planes, dtype=np.int64),
            ids=np.frombuffer(ids, dtype="<i2").reshape(-1, MAX_ACTIONS),
            weights=policy_weights(visits),
            outcome=np.asarray(outcome, dtype=np.float32),
        )
    return cache
