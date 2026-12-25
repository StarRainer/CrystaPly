"""Replay complete Ataxx games independently before exposing learning targets."""

import struct
from functools import cache
from pathlib import Path

import numpy as np

GAME = struct.Struct("<QHB")
TURN = struct.Struct("<HH")
ENTRY = struct.Struct("<HI")
SIDE = 7
FULL = (1 << 49) - 1
PAD = 17 * 49
# Each jump uses one friendly stone and one empty destination. At most 24
# squares belong to the smaller group. Each destination adds at most one clone.
MAX_ACTIONS = 24 * 17
OFFSETS = [
    (dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if max(abs(dx), abs(dy)) == 2
]


def ring(square, distance):
    x, y = square % SIDE, square // SIDE
    return sum(
        1 << t
        for t in range(49)
        if max(abs(x - t % SIDE), abs(y - t // SIDE)) == distance
    )


NEAR = [ring(i, 1) for i in range(49)]
FAR = [ring(i, 2) for i in range(49)]


def squares(bits):
    while bits:
        yield (bits & -bits).bit_length() - 1
        bits &= bits - 1


def reach(bits, masks):
    result = 0
    for i in squares(bits):
        result |= masks[i]
    return result


def features(us, them):
    empty = FULL ^ (us | them)
    return (
        us,
        them,
        empty,
        reach(us, NEAR) & empty,
        reach(them, NEAR) & empty,
        reach(us, FAR) & empty,
        reach(them, FAR) & empty,
        FULL,
    )


def index(src, dst):
    if src is None:
        return dst
    delta = src % SIDE - dst % SIDE, src // SIDE - dst // SIDE
    return (1 + OFFSETS.index(delta)) * 49 + dst


JUMPS = [{dst: index(src, dst) for dst in squares(FAR[src])} for src in range(49)]


@cache
def symmetry_tables():
    """Use the same order of rotations and reflection as Rust."""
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


def legal(planes, forbidden, white):
    us, them, empty, clones = planes[:4]
    moves = {dst: (None, dst) for dst in squares(clones)}
    for src in squares(us):
        for dst in squares(FAR[src] & empty):
            if forbidden:
                placed = us ^ (1 << src) ^ (1 << dst)
                if ((them, placed) if white else (placed, them)) in forbidden:
                    continue
            moves[JUMPS[src][dst]] = (src, dst)
    return moves


def terminal(planes, ply):
    """Score in {0,1,2} from the current player's perspective, or None."""
    us, them, empty, clones, other, jumps, theirs, _ = planes
    mobile, opponent = bool(clones | jumps), bool(other | theirs)
    if mobile and opponent and ply < 401:
        return None
    diff = us.bit_count() - them.bit_count()
    diff += (int(mobile) - int(opponent)) * empty.bit_count()
    return 1 + (diff > 0) - (diff < 0)


def records(path):
    raw = memoryview(Path(path).read_bytes())
    if raw[:8] != b"CPAX01\0\0":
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
        snapshot = us, them = 1 | (1 << 48), (1 << 6) | (1 << 42)
        history = {}
        training = False
        for ply in range(plies):
            white = ply % 2
            planes = features(us, them)
            if terminal(planes, ply) is not None:
                raise ValueError("Ataxx moves after termination")
            moves = legal(planes, history.get(snapshot), white)
            played, count = read(TURN)
            if played not in moves:
                raise ValueError("Illegal Ataxx action")
            if count:
                if count != len(moves):
                    raise ValueError("Incomplete Ataxx policy")
                entries = [read(ENTRY) for _ in range(count)]
                ids, visits = zip(*entries, strict=True)
                if set(ids) != moves.keys() or not visits[ids.index(played)]:
                    raise ValueError("Invalid legal mask or unvisited Ataxx action")
                training = True
                yield game, planes, (2 - black if white else black) / 2, ids, visits
            elif training:
                raise ValueError("Missing policy after the random opening")
            src, dst = moves[played]
            placed = (us | (1 << dst)) ^ (0 if src is None else 1 << src)
            new = (them, placed) if white else (placed, them)
            history.setdefault(snapshot, set()).add(new)
            snapshot = new
            flips = NEAR[dst] & them
            us, them = them ^ flips, placed | flips
        planes = features(us, them)
        outcome = terminal(planes, plies)
        if outcome is None and not legal(planes, history.get(snapshot), plies % 2):
            outcome = 0
        if outcome != (2 - black if plies % 2 else black):
            raise ValueError("Incorrect or premature Ataxx result")


def make_cache(path):
    path = Path(path)
    cache = path.with_suffix(".ataxx-v1.npz")
    if cache.exists() and cache.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return cache
    games, planes, outcome, ids, counts = [], [], [], bytearray(), bytearray()
    for game, features_, result, actions, visits in records(path):
        games.append(game)
        planes.append(features_)
        outcome.append(result)
        pad = MAX_ACTIONS - len(actions)
        ids.extend(struct.pack(f"<{MAX_ACTIONS}H", *actions, *([PAD] * pad)))
        counts.extend(struct.pack(f"<{MAX_ACTIONS}I", *visits, *([0] * pad)))
    if not games:
        raise ValueError("Empty Ataxx training set")
    visits = np.frombuffer(counts, dtype="<u4").reshape(-1, MAX_ACTIONS)
    with cache.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            games=np.array(games, dtype=np.int64),
            planes=np.array(planes, dtype=np.int64),
            ids=np.frombuffer(ids, dtype="<i2").reshape(-1, MAX_ACTIONS),
            weights=(visits / visits.sum(1, keepdims=True)).astype(np.float16),
            outcome=np.asarray(outcome, dtype=np.float32),
        )
    cache.with_suffix(".tmp").replace(cache)
    return cache
