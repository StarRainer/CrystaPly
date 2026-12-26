"""Local, bounded recordings of CPB2 evaluation frames, never training labels."""

from dataclasses import dataclass
import hashlib
import json
import struct

from .publish import publish
from .wire import Batch, Layout, LeafLedger

MAGIC = b"CPLEAF01"
ENTRY = struct.Struct("<IQI32s")  # window, arrival offset ns, size, reply digest
SIZE = struct.Struct("<I")
MAX_BYTES = 768 * 1024**2
MAX_BATCHES = 100_000


class Recorder:
    """Only the E payload and a fingerprint of the checked R leave the worker."""

    def __init__(self, stream):
        self.stream = stream
        self.stream.write(MAGIC)
        self.origin = None
        self.count = 0

    def __call__(self, window, arrived, frame, reply):
        if self.origin is None:
            self.origin = arrived
        self.count += 1
        if (
            self.count > MAX_BATCHES
            or self.stream.tell() + ENTRY.size + len(frame) > MAX_BYTES
        ):
            raise ValueError("Trace too large, capture a smaller sample")
        self.stream.write(
            ENTRY.pack(
                window,
                arrived - self.origin,
                len(frame),
                hashlib.sha256(reply).digest(),
            )
        )
        self.stream.write(frame)


def seal(path, destination, info):
    """Bind the complete recording to its validated search, then publish once."""
    (report,) = info["worker_reports"]
    metadata = {
        key: info[key]
        for key in (
            "game",
            "model_id",
            "worker_id",
            "dataset_id",
            "workload_id",
            "engine_commit",
            "backend",
            "scheduler",
            "count",
        )
    }
    metadata.update(
        batches=report["wire"]["batches"],
        checked=report["wire"]["checked"],
        rows=report["inference"]["rows"],
        layout_digest=report["inference"]["layout_digest"],
    )
    encoded = json.dumps(metadata, sort_keys=True).encode()
    with path.open("ab") as stream:
        stream.write(encoded)
        stream.write(SIZE.pack(len(encoded)))
        if stream.tell() + 32 > MAX_BYTES:
            raise ValueError("Trace too large, capture a smaller sample")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").digest()
    with path.open("ab") as stream:
        stream.write(checksum)
    publish(path, destination)


@dataclass(frozen=True, slots=True)
class Request:
    window: int
    offset_ns: int
    frame: memoryview
    expected: bytes

    def check(self, reply):
        if hashlib.sha256(reply).digest() != self.expected:
            raise ValueError("Replay prediction differs from recorded reply")


def load_trace(path, model):
    """Check a trusted local recording and its model before timing any work."""
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise ValueError("Trace too large")
    with path.open("rb") as stream:
        data = memoryview(stream.read(size + 1))
    footer = 32 + SIZE.size
    if (
        not len(MAGIC) + footer < len(data) <= MAX_BYTES
        or data[: len(MAGIC)] != MAGIC
        or hashlib.sha256(data[:-32]).digest() != data[-32:]
    ):
        raise ValueError("Invalid trace format, size or checksum")
    (size,) = SIZE.unpack_from(data, -footer)
    end = len(data) - footer - size
    if not len(MAGIC) < end or not 0 < size <= 65536:
        raise ValueError("Invalid trace metadata")
    info = json.loads(bytes(data[end:-footer]))
    if hashlib.sha256(model).hexdigest() != info["model_id"]:
        raise ValueError("Wrong model for leaf trace")
    layout = Layout.inspect(model, info["game"])
    limit = info["scheduler"]["batch_size"]
    if not 1 <= limit <= 512 or not 1 <= info["batches"] <= MAX_BATCHES:
        raise ValueError("Invalid trace configuration")
    requests = []
    ledger = LeafLedger()
    pos = len(MAGIC)
    current = previous = rows = 0
    for number in range(1, info["batches"] + 1):
        if pos + ENTRY.size > end:
            raise ValueError("Missing trace request")
        window, offset, length, expected = ENTRY.unpack_from(data, pos)
        pos += ENTRY.size
        if (
            pos + length > end
            or not 1 <= window <= current + 1
            or window < current
            or offset < previous
            or (number == 1 and offset)
        ):
            raise ValueError("Invalid trace sequence")
        if window != current:
            ledger.close_window()
        frame = data[pos : pos + length]
        batch = Batch.parse(frame, layout, number, limit)
        ledger.accept(batch)
        rows += batch.rows
        requests.append(Request(window, offset, frame, expected))
        pos += length
        current, previous = window, offset
    ledger.close_window()
    checked = info["game"] == "amazons" or info["scheduler"]["check_inference"]
    if (
        pos != end
        or ledger.roots != info["count"]
        or rows != info["rows"]
        or info["checked"] != (rows if checked else 0)
    ):
        raise ValueError("Incomplete leaf trace")
    info["trace_id"] = data[-32:].hex()
    return info, requests
