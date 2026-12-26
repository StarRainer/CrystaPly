"""Local, versioned Amazons training records. One ID covers both sides and phases."""

import struct
from functools import cache
from pathlib import Path

import numpy as np

from .targets import SEARCH, Proof, Target, policy_weights

HEADER = struct.Struct("<QQQQBBHf")
HEADER_V2 = struct.Struct("<QQQQBBHH")
ENTRY = struct.Struct("<BBI")
SIDE = 8
MAX_ACTIONS = 108
PAD = 65 * 64
DIRECTIONS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


@cache
def ray_masks():
    """Squares that must be empty, including the destination."""
    masks = [0] * 4096
    for src in range(64):
        for dx, dy in DIRECTIONS:
            x, y = src % 8 + dx, src // 8 + dy
            path = 0
            while 0 <= x < 8 and 0 <= y < 8:
                dst = y * 8 + x
                path |= 1 << dst
                masks[64 * src + dst] = path
                x += dx
                y += dy
    return tuple(masks)


@cache
def _rays_by_source():
    masks = ray_masks()
    return tuple(
        tuple((dst, ray) for dst, ray in enumerate(masks[i : i + 64]) if ray)
        for i in range(0, 4096, 64)
    )


def legal_ids(us, occupied, shooter):
    """Enumerate the full policy mask independently of the Rust generator."""
    if not 0 <= us < 2**64:
        raise ValueError("Invalid Amazons queen mask")
    origins = us if shooter == 64 else 1 << shooter
    rays = _rays_by_source()
    actions = set()
    while origins:
        src = (origins & -origins).bit_length() - 1
        origins &= origins - 1
        base = 64 * (src if shooter == 64 else 64)
        actions.update(base + dst for dst, ray in rays[src] if not ray & occupied)
    return actions


def _check_terminal(expected, last_target, has_proof):
    if expected is None:
        return
    us, them, walls, shooter, outcome = expected
    if shooter != 64 or outcome != 0 or legal_ids(us, us | them | walls, shooter):
        raise ValueError("Incomplete Amazons game or incorrect result")
    # One teacher plays the whole game. Any proof rules out plain UCT.
    last_target.check_terminal(require_win_proof=has_proof)


def _decisions(raw, v2):
    """Decode individual records before checking the sequence of played moves."""
    pos = 8
    rays = ray_masks()
    while pos < len(raw):
        if v2:
            if pos + HEADER_V2.size + SEARCH.size > len(raw):
                raise ValueError("Truncated search header")
            game, us, them, walls, shooter, outcome, played, count = (
                HEADER_V2.unpack_from(raw, pos)
            )
            pos += HEADER_V2.size
            metadata = SEARCH.unpack_from(raw, pos)
            pos += SEARCH.size
        else:
            if pos + HEADER.size > len(raw):
                raise ValueError("Truncated record header")
            game, us, them, walls, shooter, outcome, count, estimate = (
                HEADER.unpack_from(raw, pos)
            )
            pos += HEADER.size
            if not -1.001 <= estimate <= 1.001:
                raise ValueError("Invalid root estimate")
        end = pos + ENTRY.size * count
        if (
            not 1 <= count <= MAX_ACTIONS
            or end > len(raw)
            or shooter > 64
            or outcome > 1
        ):
            raise ValueError("Invalid record header")
        if (
            us & them
            or (us | them) & walls
            or us.bit_count() != 4
            or them.bit_count() != 4
        ):
            raise ValueError("Bad piece masks")
        if shooter < 64 and not (us >> shooter) & 1:
            raise ValueError("Missing shooting queen")
        ids, counts = [], []
        occupied = us | them | walls
        for src, dst, visits in ENTRY.iter_unpack(raw[pos:end]):
            if (src == 64) != (shooter < 64) or src > 64 or dst >= 64:
                raise ValueError("Invalid action")
            if not v2:
                # Older shards may contain only a subset of the legal actions.
                origin = shooter if src == 64 else src
                ray = rays[64 * origin + dst]
                if not (us >> origin) & 1 or not ray or ray & occupied:
                    raise ValueError("Illegal policy action")
            ids.append(src * 64 + dst)
            counts.append(visits)
        unique = set(ids)
        if not sum(counts) or len(unique) != len(ids):
            raise ValueError("Missing visits or duplicate moves")
        if v2:
            if unique != legal_ids(us, occupied, shooter):
                raise ValueError("Invalid Amazons legal action mask")
            target = Target.from_search(
                tuple(ids), tuple(counts), outcome, played, metadata
            )
            if target.proof == Proof.DRAW:
                raise ValueError("Amazons cannot end in a draw")
        else:
            target = Target(tuple(ids), tuple(counts), outcome, None, estimate)
        yield game, us, them, walls, shooter, target
        pos = end


def samples(path):
    """Read targets and check v2 games from the first recorded move to the last shot."""
    raw = memoryview(Path(path).read_bytes())
    if raw[:8] == b"CPAZ01\0\0":
        yield from _decisions(raw, v2=False)
        return
    if raw[:8] != b"CPAZ02\0\0":
        raise ValueError("Unknown shard format")

    previous_game = expected = None
    last_target = None
    has_proof = False
    seen = set()
    for game, us, them, walls, shooter, target in _decisions(raw, v2=True):
        if game != previous_game:
            _check_terminal(expected, last_target, has_proof)
            if shooter != 64 or game in seen or game >= 2**63:
                raise ValueError("Invalid start of an Amazons game")
            seen.add(game)
            previous_game = game
            has_proof = False
        elif expected != (us, them, walls, shooter, target.outcome):
            raise ValueError("Amazons position or outcome disagrees with prior action")
        else:
            target.check_after(last_target, same_player=shooter != 64)
        has_proof |= target.proof != Proof.UNKNOWN
        src, dst = divmod(target.played_action, 64)
        if shooter == 64:
            moved = us ^ (1 << src) ^ (1 << dst)
            expected = moved, them, walls, dst, target.outcome
        else:
            expected = them, us, walls | (1 << dst), 64, 1 - target.outcome
        last_target = target
        yield game, us, them, walls, shooter, target
    _check_terminal(expected, last_target, has_proof)


def records(path):
    """Keep the v1 training interface for either shard version."""
    for game, us, them, walls, shooter, target in samples(path):
        yield (
            game,
            us,
            them,
            walls,
            shooter,
            target.outcome,
            target.root_value,
            list(target.actions),
            list(target.policy_counts),
        )


def reach(bits, free):
    result = np.zeros_like(bits)
    for dx, dy in DIRECTIONS:
        shift = 8 * dy + dx
        edge = (
            0xFEFEFEFEFEFEFEFE
            if dx == 1
            else 0x7F7F7F7F7F7F7F7F
            if dx == -1
            else 0xFFFFFFFFFFFFFFFF
        )
        allowed = free & np.uint64(edge)
        wave = bits
        for _ in range(7):
            wave = ((wave << shift) if shift > 0 else (wave >> -shift)) & allowed
            result |= wave
    return result


def make_cache(path):
    """Cache packed planes and compact padded policy rows alongside a complete shard."""
    path = Path(path)
    cache = path.with_suffix(".v2.npz")
    if cache.exists() and cache.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return cache
    # Preallocate for all samples without materializing Python objects for every move.
    games, boards, outcomes, estimates, ids, counts = (
        [],
        [],
        [],
        [],
        bytearray(),
        bytearray(),
    )
    for game, us, them, walls, shooter, outcome, estimate, actions, visits in records(
        path
    ):
        # Legacy shards used unsigned IDs. They remain readable for inspection.
        if game >= 2**63:
            raise ValueError(f"Game ID {game} exceeds the signed 64-bit cache range")
        games.append(game)
        boards.append((us, them, walls, (1 << shooter) if shooter < 64 else 0))
        outcomes.append(outcome)
        estimates.append(estimate)
        pad = MAX_ACTIONS - len(actions)
        ids.extend(struct.pack("<108H", *(actions + [PAD] * pad)))
        counts.extend(struct.pack("<108I", *(visits + [0] * pad)))
    if not games:
        raise ValueError("Empty shard")
    us, them, walls, shot = np.asarray(boards, dtype=np.uint64).T
    free = ~(us | them | walls)
    phase = (shot != 0).astype(np.uint64) * np.uint64(0xFFFFFFFFFFFFFFFF)
    planes = np.stack(
        (us, them, walls, shot, phase, reach(us, free), reach(them, free), free), axis=1
    )
    ids = np.frombuffer(ids, dtype="<u2").reshape(-1, MAX_ACTIONS)
    counts = np.frombuffer(counts, dtype="<u4").reshape(-1, MAX_ACTIONS)
    weights = policy_weights(counts)
    with cache.with_suffix(".tmp").open("wb") as f:
        np.savez(
            f,
            games=np.array(games, dtype=np.int64),
            planes=planes.view(np.int64),
            ids=ids.astype(np.int16),
            weights=weights,
            outcome=np.asarray(outcomes, dtype=np.uint8),
            estimates=np.asarray(estimates, dtype=np.float32),
        )
    cache.with_suffix(".tmp").replace(cache)
    return cache


def adjacent(bits, free):
    sides = ((bits << 1) & np.uint64(0xFEFEFEFEFEFEFEFE)) | (
        (bits >> 1) & np.uint64(0x7F7F7F7F7F7F7F7F)
    )
    rows = sides | bits
    return (sides | (rows << 8) | (rows >> 8)) & free


def arrivals(a, b, free, step):
    """Compare distances with static blockers, leaving equal arrivals neutral."""
    mine, theirs = np.zeros_like(a), np.zeros_like(b)
    seen_a, seen_b = a.copy(), b.copy()
    while (a | b).any():
        mine |= a & ~b & ~seen_b
        theirs |= b & ~a & ~seen_a
        a = step(a, free) & ~seen_a
        b = step(b, free) & ~seen_b
        seen_a |= a
        seen_b |= b
    return mine, theirs, seen_a & ~seen_b, seen_b & ~seen_a


def territory(planes):
    us, them, _, _, _, qa, qb, free = planes.view(np.uint64).T
    ka, kb = adjacent(us, free), adjacent(them, free)
    q1, q2, only1, only2 = arrivals(qa, qb, free, reach)
    k1, k2, _, _ = arrivals(ka, kb, free, adjacent)
    return np.stack((ka, kb, q1, q2, k1, k2, only1, only2), axis=1).view(planes.dtype)


def territory_cache(cache, planes):
    path = cache.with_suffix(".territory.npy")
    if path.exists() and path.stat().st_mtime_ns >= cache.stat().st_mtime_ns:
        return np.load(path)
    masks = np.empty_like(planes)
    for i in range(0, len(planes), 8192):
        masks[i : i + 8192] = territory(planes[i : i + 8192])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, masks)
    tmp.replace(path)
    return masks


def future_arrows(games, planes, outcome):
    """Return our future arrows and all observed future arrows, never crossing games.

    The terminal board is absent. Neither its last shot nor unused cells have
    a label. Both stages of a turn include its shot when it can be observed.
    """
    if len(games) % 2 or not len(games):
        raise ValueError("Expected complete turns")
    turns = games[::2]
    won = outcome[::2].astype(bool)
    walls = planes[::2, 2]
    if not (
        (turns == games[1::2]).all()
        and (planes[::2, 3] == 0).all()
        and (planes[1::2, 3] != 0).all()
        and (outcome[::2] == outcome[1::2]).all()
        and (walls == planes[1::2, 2]).all()
    ):
        raise ValueError("Inconsistent move and shot")
    same = turns[1:] == turns[:-1]
    if (won[1:][same] == won[:-1][same]).any():
        raise ValueError("Inconsistent perspective at turn boundary")
    # XOR prefix differences are set differences because arrows never move.
    delta = np.zeros_like(walls)
    delta[:-1] = np.where(same, walls[1:] ^ walls[:-1], 0)
    changes = delta[:-1][same].view(np.uint64)
    if (
        (changes == 0).any()
        or (changes & (changes - np.uint64(1))).any()
        or (delta & walls).any()
    ):
        raise ValueError("Expected one new arrow per turn")
    ends = np.flatnonzero(np.r_[~same, True])
    last = np.repeat(ends, np.diff(np.r_[-1, ends]))
    if len(ends) != len(np.unique(turns)):
        raise ValueError("Game records must be contiguous")
    prefix = np.bitwise_xor.accumulate(np.where(won, delta, 0))
    winner = prefix[last] ^ prefix ^ np.where(won, delta, 0)
    observed = walls[last] ^ walls
    ours = np.where(won, winner, observed ^ winner)
    return np.repeat(np.stack((ours, observed), axis=1), 2, axis=0)


def symmetry_tables():
    """Mapping from an old square to its new location, plus inverses for planes."""
    squares = np.arange(64).reshape(8, 8)
    inverse = np.stack(
        [
            np.rot90(x, k).reshape(-1)
            for x in (squares, squares[:, ::-1])
            for k in range(4)
        ]
    )
    forward = np.argsort(inverse, axis=1)
    moves = np.full((8, PAD + 1, 3), 64 * 60, dtype=np.int64)
    for t, transform in enumerate(forward):
        for target in range(64):
            moves[t, 4096 + target, 0] = 2 * 64 + transform[target]
            for origin in range(64):
                a, b = int(transform[origin]), int(transform[target])
                dx, dy = b % 8 - a % 8, b // 8 - a // 8
                distance = max(abs(dx), abs(dy))
                if not distance or (dx and dy and abs(dx) != abs(dy)):
                    continue
                ray = DIRECTIONS.index((dx // distance, dy // distance))
                channel = 3 + 7 * ray + distance - 1
                moves[t, origin * 64 + target] = (a, 64 + b, channel * 64 + a)
    return inverse.copy(), moves
