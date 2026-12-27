"""Versioned search evidence stored separately from the historical trajectory."""

from dataclasses import dataclass
import hashlib
from itertools import groupby
import json
from pathlib import Path
import tempfile
import struct

from . import ataxx, records
from .generate import MAGIC, digest
from .publish import publish
from .targets import SEARCH, PackedTarget, Proof, Target, search_policy

MAGIC_RESULT = b"CPRA01\0\0"
SIZE = struct.Struct("<I")
GAME = struct.Struct("<Q")
DECISION = struct.Struct("<HBQH")  # absolute index, phase, elapsed ns, action count
ENTRY = struct.Struct("<HI")  # policy ID, raw visits


@dataclass(frozen=True, slots=True)
class Decision:
    game: int
    index: int
    phase: int
    played: int
    target: Target | PackedTarget | None
    empty: int
    opening: tuple[int, ...] = ()

    def original(self):
        if isinstance(self.target, PackedTarget):
            return self.target.unpack()
        return self.target

    @property
    def key(self):
        return self.game, self.index, self.phase


def decisions(path, game, *, compact=False, dataset_id=None, ordered=False):
    """Keep opening moves in replay order but label only searched decisions."""
    if game == "ataxx":
        for gid, ply, played, planes, target in ataxx.turns(
            path, compact=compact, dataset_id=dataset_id, ordered=ordered
        ):
            yield Decision(gid, ply, 0, played, target, planes[2].bit_count())
    elif game == "amazons":
        for gid, us, them, walls, shooter, target in records.samples(
            path, compact=compact, dataset_id=dataset_id
        ):
            if ordered:
                full = target.unpack() if compact else target
                if full.actions != tuple(sorted(full.actions)):
                    raise ValueError("Unexpected Amazons action order")
            phase = int(shooter < 64)
            index = 2 * walls.bit_count() + phase
            yield Decision(
                gid,
                index,
                phase,
                target.played_action,
                target,
                56 - walls.bit_count(),
                (us, them, walls),
            )
    else:
        raise ValueError("Unknown game")


@dataclass(frozen=True, slots=True)
class Annotation:
    actions: tuple[int, ...]
    visits: tuple[int, ...]
    value: float
    budget: int
    proof: Proof
    best: int
    elapsed_ns: int
    policy: tuple[int, ...]


def decode(payload, game):
    """Decode the little-endian length-prefixed game replies from the Rust worker."""
    rows = {}
    pos = 0

    def read(layout, end):
        nonlocal pos
        if pos + layout.size > end:
            raise ValueError("Truncated reanalysis frame")
        values = layout.unpack_from(payload, pos)
        pos += layout.size
        return values

    while pos < len(payload):
        (size,) = read(SIZE, len(payload))
        end = pos + size
        if end > len(payload):
            raise ValueError("Truncated game reply")
        (gid,) = read(GAME, end)
        if gid % 20 == 0 or pos == end:
            raise ValueError("Held-out or empty reanalysis game")
        while pos < end:
            index, phase, elapsed, count = read(DECISION, end)
            key = gid, index, phase
            if key in rows or not 1 <= count <= (
                ataxx.MAX_ACTIONS if game == "ataxx" else records.MAX_ACTIONS
            ):
                raise ValueError("Duplicate decision or invalid action count")
            metadata = read(SEARCH, end)
            entries = [read(ENTRY, end) for _ in range(count)]
            actions, visits = zip(*entries, strict=True)
            if len(set(actions)) != count:
                raise ValueError("Duplicate action")
            proof, policy = search_policy(actions, visits, metadata)
            if game == "amazons" and proof == Proof.DRAW:
                raise ValueError("Amazons cannot draw")
            value, budget, _, best = metadata
            rows[key] = Annotation(
                actions, visits, value, budget, proof, best, elapsed, policy
            )
    return rows


def validate(source, row, factor):
    """Bind actions by ID. A new recommendation never changes the move played."""
    if set(source.actions) != set(row.actions) or row.budget != source.budget * factor:
        raise ValueError("Search mask or budget differs from requested decision")
    if Proof.UNKNOWN not in (source.proof, row.proof) and source.proof != row.proof:
        raise ValueError("Contradictory proofs for the same position")


def check_played(decision, row, result):
    """Check a solved successor or terminal score in the parent's perspective."""
    if result == Proof.UNKNOWN:
        return
    proof = decision.target.proof
    if proof == Proof.UNKNOWN and row is not None:
        proof = row.proof
        # An alternative to a winning or drawing recommendation can be worse.
        if decision.played != row.best and result <= proof:
            return
    if proof != Proof.UNKNOWN and proof != result:
        raise ValueError("Search proof contradicts the played continuation")


def save(path, info, payload, *, verify_inputs=None):
    header = json.dumps(info, sort_keys=True).encode("utf8")
    data = MAGIC_RESULT + SIZE.pack(len(header)) + header + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    # A closed, verified temporary file is published without replacing
    # a competing writer's result. No partial header is visible to the trainer.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "result"
        checksum = hashlib.sha256(data).digest()
        with staged.open("xb") as stream:
            stream.write(data)
            stream.write(checksum)
        with staged.open("rb") as stream:
            if stream.read(len(data)) != data or stream.read() != checksum:
                raise ValueError("Written reanalysis file did not verify")
        if verify_inputs:
            verify_inputs()
        publish(staged, path)


def load(path):
    raw = Path(path).read_bytes()
    data = memoryview(raw)[:-32]
    if (
        len(data) < 12
        or data[:8] != MAGIC_RESULT
        or hashlib.sha256(data).digest() != raw[-32:]
    ):
        raise ValueError("Invalid reanalysis file or checksum")
    (size,) = SIZE.unpack_from(data, 8)
    info = json.loads(bytes(data[12 : 12 + size]))
    if (
        info["game"] not in MAGIC
        or not isinstance(info["factor"], int)
        or info["factor"] < 1
    ):
        raise ValueError("Unknown game or invalid search multiplier")
    rows = decode(data[12 + size :], info["game"])
    if not rows or len(rows) != info["count"]:
        raise ValueError("Incomplete annotation set")
    return info, rows


def aligned(path, game, info, rows):
    """Yield matches in the trainer's row order, checking every key exactly once."""
    if info["game"] != game or info["dataset_id"] != digest(path):
        raise ValueError("Annotation source mismatch")
    yield from match_replay(
        decisions(path, game, dataset_id=info["dataset_id"]), info["factor"], rows
    )


def match_replay(replay, factor, rows, originals=None):
    """Inspect all played continuations, including unselected neighbors."""
    found = 0
    index = 0
    for _, group in groupby(replay, key=lambda r: r.game):
        previous = None
        for decision in group:
            if decision.target is None:
                continue
            annotation = rows.get(decision.key)
            if annotation:
                original = (
                    decision.original()
                    if originals is None
                    else originals[decision.key]
                )
                validate(original, annotation, factor)
                yield index, decision, annotation
                found += 1
            proof = annotation.proof if annotation else Proof.UNKNOWN
            if proof == Proof.UNKNOWN:
                proof = decision.target.proof
            if previous and proof != Proof.UNKNOWN:
                # Only a queen move followed by a shot keeps the same player.
                check_played(*previous, proof if decision.phase == 1 else -proof)
            previous = decision, annotation
            index += 1
        if previous:
            last, row = previous
            result = 2 * last.target.outcome - 1
            check_played(last, row, result)
            if (
                row
                and result == 1
                and row.proof != Proof.WIN
                and row.visits[row.actions.index(last.played)]
            ):
                raise ValueError("A visited terminal win needs a proof")
    if found != len(rows):
        raise ValueError("Unknown reanalysis decision")


def mix_policy(source, row, fraction):
    """Mix normalized policies by action ID, keeping a proven move decisive."""
    import numpy as np

    counts = np.asarray(source.policy_counts, dtype=np.float64)
    original = counts / counts.sum()
    if fraction == 0:
        return original
    scores = dict(zip(row.actions, row.policy, strict=True))
    counts = np.array([scores[a] for a in source.actions], dtype=np.float64)
    deeper = counts / counts.sum()
    if row.proof in (Proof.WIN, Proof.DRAW):
        return deeper
    if source.proof in (Proof.WIN, Proof.DRAW):
        return original
    return (1 - fraction) * original + fraction * deeper


def apply(shard, path, game, info, rows, fraction):
    """Update the in-memory training weights only, leaving cached rows untouched."""
    import numpy as np

    for i, decision, annotation in aligned(path, game, info, rows):
        target = decision.target
        count = len(target.actions)
        if shard["games"][i] != decision.game or not np.array_equal(
            shard["ids"][i, :count], target.actions
        ):
            raise ValueError("Cached decision differs from the replay")
        if fraction:
            shard["weights"][i, :count] = mix_policy(target, annotation, fraction)
