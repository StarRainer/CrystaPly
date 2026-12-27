"""Bind both players' search evidence to a verified Ataxx match log."""

from pathlib import Path
import struct

from games.ataxx.verify import Board, NEAR, SIDE, index
from training import ataxx
from training.generate import MAGIC, digest
from training.targets import Proof, SEARCH, search_policy

# The worker sends only searched turns of normally completed games.
FRAME = struct.Struct("<QI")
MAX_GAME_BYTES = 401 * (
    ataxx.TURN.size + SEARCH.size + ataxx.MAX_ACTIONS * ataxx.ENTRY.size
)


def action(x, y, u, v):
    src, dst = x + SIDE * y, u + SIDE * v
    return index(None if NEAR[src] & (1 << dst) else src, dst)


def checked_turns(opening, moves, frame, visits):
    """Keep timed visits as the replay budget. Never synthesize a missing count."""
    board = Board()
    data = bytearray()
    if opening != "-":
        for text in opening.split(","):
            played = action(*map(int, text.split()))
            board.advance(played)
            data.extend(ataxx.TURN.pack(played, 0))
    offset = 0
    usable = True
    for move in moves:
        _, x, y, u, v, _, total, _, limited = map(int, move.split())
        if offset + ataxx.TURN.size + SEARCH.size > len(frame):
            raise ValueError("Truncated target header")
        played, count = ataxx.TURN.unpack_from(frame, offset)
        offset += ataxx.TURN.size
        value, budget, proof, best = SEARCH.unpack_from(frame, offset)
        if (
            played != best
            or played != action(x, y, u, v)
            or count != len(board.moves)
            or budget != (visits or 2**32 - 1)
            or not -1 <= value <= 1
        ):
            raise ValueError("Search evidence disagrees with the played turn")
        if limited and proof != Proof.UNKNOWN:
            raise ValueError("A proven root cannot also stop at capacity")
        if visits and total != visits and proof == Proof.UNKNOWN and not limited:
            raise ValueError("Unexplained early search stop")
        if not visits:
            SEARCH.pack_into(frame, offset, value, total, proof, best)
        offset += SEARCH.size
        end = offset + count * ataxx.ENTRY.size
        if end > len(frame) or not count:
            raise ValueError("Missing legal actions in evidence")
        actions, counts = zip(*ataxx.ENTRY.iter_unpack(frame[offset:end]), strict=True)
        if actions != tuple(board.moves) or sum(counts) != total:
            raise ValueError("Mismatched legal actions or visit totals")
        if total:
            search_policy(actions, counts, (value, budget, proof, best))
        elif proof != Proof.UNKNOWN:
            raise ValueError("A search with no visits cannot prove the outcome")
        # A deadline can expire after root expansion or before visiting the
        # chosen move. Keep the evidence separate from valid training shards.
        usable &= counts[actions.index(played)] > 0
        board.advance(played)
        offset = end
    if offset != len(frame) or board.outcome is None:
        raise ValueError("Incomplete or trailing match evidence")
    data.extend(frame)
    return board.ply, data, usable


def archive(directory: Path, first_id, openings, raw, visits):
    """Publish CPAX02 only after replay. Game IDs retain gaps for forfeits."""
    source = directory / "search.part"
    pending = directory / "targets.part"
    names = ("teacher", "opponent")
    turns = dict.fromkeys(names, 0)
    faults = []
    unvisited = {}
    games = 0
    with source.open("rb") as stream, pending.open("xb") as shard:
        shard.write(MAGIC["ataxx"])
        for number, line in enumerate(raw.decode("ascii").splitlines()):
            game = first_id + number
            pair, seat = divmod(number, 2)
            header, *moves = line.split(";")
            _, _, result, reason = header.split()
            if reason != "normal":
                faults.append(game)
                continue
            prefix = stream.read(FRAME.size)
            if len(prefix) != FRAME.size:
                raise ValueError("Truncated evidence header")
            position, size = FRAME.unpack(prefix)
            if position != number or not 0 < size <= MAX_GAME_BYTES:
                raise ValueError("Wrong evidence frame or size")
            frame = bytearray(stream.read(size))
            if len(frame) != size:
                raise ValueError("Truncated evidence frame")
            plies, data, usable = checked_turns(openings[pair], moves, frame, visits)
            black = 1 + int(result) * (1 - 2 * seat)
            record = ataxx.GAME.pack(game, plies, black) + data
            if not usable:
                path = directory / f"unvisited-{game}.raw"
                with path.open("xb") as file:
                    file.write(record)
                unvisited[path.name] = digest(path)
                continue
            shard.write(record)
            games += 1
            for move in moves:
                turns[names[int(move.split()[0])]] += 1
        if stream.read(1):
            raise ValueError("Unexpected game in match evidence")
    fingerprint = digest(pending)
    verified = sum(
        target is not None
        for *_, target in ataxx.turns(pending, ordered=True, dataset_id=fingerprint)
    )
    if verified != sum(turns.values()):
        raise ValueError("Wrong number of archived searches")
    if (directory / "games.txt").read_bytes() != raw:
        raise ValueError("The game log changed during capture")
    pending.rename(directory / "targets.bin")
    source.unlink()
    return dict(
        first_id=first_id,
        games=games,
        turns=turns,
        forfeits=faults,
        unvisited=unvisited,
        sha256=fingerprint,
        log_sha256=digest(directory / "games.txt"),
    )
