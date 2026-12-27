"""Bounded, alternating binary frames for Rust search and Python inference.

The protocol and its tests use only the Python standard library. All integers
are little-endian. Every work window is explicitly closed before evaluation.
"""

from dataclasses import dataclass
import json
import secrets
import struct
import time

from .model_format import inspect_model

FRAME = struct.Struct("<IcQ")
NUMBER = struct.Struct("<Q")
BATCH = struct.Struct("<QHH")
ROW = struct.Struct("<QIHH")
MAX_BYTES = 32 * 1024 * 1024
MAX_GAMES = 16


def exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise ValueError("Incomplete worker frame")
        data.extend(chunk)
    return data


def send(stream, kind, job, payload=b""):
    if len(payload) > MAX_BYTES:
        raise ValueError("Frame too large")
    stream.write(FRAME.pack(len(payload), kind, job))
    stream.write(payload)
    stream.flush()


def receive(stream, job):
    size, kind, actual = FRAME.unpack(exact(stream, FRAME.size))
    if actual != job or size > MAX_BYTES:
        raise ValueError("Invalid job or frame size")
    if kind == b"X":
        raise ValueError("Rust worker rejected the task window")
    return kind, exact(stream, size)


@dataclass(frozen=True, slots=True)
class Layout:
    side: int
    planes: int
    pad: int
    columns: int

    @classmethod
    def inspect(cls, model, game):
        planes, *_ = inspect_model(model, game, local=True)
        return cls.from_planes(game, planes)

    @classmethod
    def from_planes(cls, game, planes):
        if (game, planes) not in (("ataxx", 8), ("amazons", 8), ("amazons", 16)):
            raise ValueError("Unknown feature layout")
        return (
            cls(7, planes, 17 * 49, 24 * 17)
            if game == "ataxx"
            else cls(8, planes, 65 * 64, 108)
        )

    def descriptor(self):
        # Version 1 of the packed planes. FP32 scores on both ends.
        return struct.pack(
            "<4sBBBBHH", b"CPB2", self.side, self.planes, 1, 32, self.pad, self.columns
        )


@dataclass(frozen=True, slots=True)
class Batch:
    rows: int
    width: int
    tokens: memoryview
    ids: memoryview
    boards: memoryview

    @classmethod
    def parse(cls, frame, layout, number, limit):
        if len(frame) < BATCH.size:
            raise ValueError("Truncated evaluation")
        batch, n, k = BATCH.unpack_from(frame)
        if batch != number or not 1 <= n <= limit or not 1 <= k <= layout.columns:
            raise ValueError("Bad evaluation sequence or shape")
        meta = BATCH.size + ROW.size * n
        end = meta + 2 * n * k
        if len(frame) != end + 8 * n * layout.planes:
            raise ValueError("Incorrect evaluation length")
        data = memoryview(frame)
        return cls(n, k, data[:meta], data[meta:end], data[end:])

    def reply(self, projected, scores):
        # Compare contiguous bytes in bulk. memoryview equality checks each
        # logical element even though both projections use the same encoding.
        if projected != bytes(self.ids) or len(scores) != 4 * self.rows * (
            self.width + 5
        ):
            raise ValueError("Wrong policy projection or output shape")
        return b"".join((self.tokens[: BATCH.size], projected, scores))


def replay_windows(payload):
    lines = payload.splitlines(keepends=True)
    for i in range(0, len(lines), MAX_GAMES):
        yield b"".join(lines[i : i + MAX_GAMES])


class LeafLedger:
    """Track request identity across ordered windows, including empty ones."""

    def __init__(self):
        self.sequences = {}
        self.last_tree = self.batches = self.roots = 0

    def close_window(self):
        self.roots += len(self.sequences)
        self.last_tree = max(self.sequences, default=self.last_tree)
        self.sequences.clear()

    def accept(self, batch):
        self.batches += 1
        # Local proofs can skip sequence numbers. A new tree always
        # starts with expansion, and IDs never survive a closed window.
        for i, (tree, seq, _, row) in enumerate(
            ROW.iter_unpack(batch.tokens[BATCH.size :])
        ):
            previous = self.sequences.get(tree)
            if (
                tree <= self.last_tree
                or row != i
                or (seq != 0 if previous is None else seq <= previous[0])
                or (previous is not None and previous[1] == self.batches)
            ):
                raise ValueError("Stale or duplicate tree request")
            self.sequences[tree] = (seq, self.batches)


def exchange(
    source,
    sink,
    model,
    game,
    windows,
    limit,
    evaluate,
    consume,
    progress,
    *,
    record=None,
    layout=None,
):
    """Drive the worker to its unique end frame and EOF. Caller checks exit."""
    if layout is None:
        layout = Layout.inspect(model, game)
    job = secrets.randbelow(2**64 - 1) + 1
    descriptor = layout.descriptor()
    # Only the handshake is bounded by the worker's local model size.
    size = len(descriptor) + len(model)
    if size > 0xFFFF_FFFF:
        raise ValueError("Handshake exceeds the frame length field")
    sink.write(FRAME.pack(size, b"H", job))
    sink.write(descriptor)
    sink.write(model)
    sink.flush()
    if receive(source, job) != (b"K", descriptor):
        raise ValueError("Worker model or layout mismatch")
    progress()
    ledger = LeafLedger()
    count = 0
    histogram = {}
    for count, window in enumerate(windows, start=1):
        serial = NUMBER.pack(count)
        send(sink, b"W", job, serial + window)
        send(sink, b"G", job, serial)
        while True:
            kind, frame = receive(source, job)
            if kind == b"A":
                if not frame or receive(source, job) != (b"D", serial):
                    raise ValueError("Incomplete work window")
                ledger.close_window()
                consume(frame)
                progress()
                break
            if kind != b"E":
                raise ValueError("Unexpected reply from search worker")
            if record is not None:
                received_ns = time.perf_counter_ns()
            batch = Batch.parse(frame, layout, ledger.batches + 1, limit)
            width = str(batch.rows)
            histogram[width] = histogram.get(width, 0) + 1
            ledger.accept(batch)
            reply = evaluate(batch)
            if record is not None:
                record(count, received_ns, frame, reply)
            send(sink, b"R", job, reply)
            progress()
    if not count:
        raise ValueError("Empty evaluation job")
    send(sink, b"F", job)
    sink.close()
    kind, summary = receive(source, job)
    if kind != b"Z" or source.read(1):
        raise ValueError("Expected one end frame followed by EOF")
    report = json.loads(summary)
    if (
        report["wire"]["batches"] != ledger.batches
        or report.get("scheduler", {}).get("batch_sizes") != histogram
    ):
        raise ValueError("Incomplete evaluation report")
    report["wire"]["roots"] = ledger.roots
    return report
