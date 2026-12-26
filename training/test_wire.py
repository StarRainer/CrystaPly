"""Exercise live Rust workers and failure paths without NumPy, Torch or a GPU."""

import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from games.ataxx.verify import index
from training import wire
from training.supervisor import monitor

EXAMPLES = Path(os.environ.get("CRYSTAPLY_TEST_EXAMPLES", "target/release/examples"))


def command(game):
    name = "ataxx_reanalyze" if game == "ataxx" else "reanalyze"
    return EXAMPLES / (name + (".exe" if os.name == "nt" else ""))


def weights(game):
    magic, head = (b"CPAXNET1", 18) if game == "ataxx" else (b"CPAZNET1", 60)
    return struct.pack("<8sII", magic, 16, 0) + bytes(4 * (73 * 16 + 17 * head))


def history(game):
    if game == "ataxx":
        ids = [
            index(*move) for move in ((0, 2), (42, 30), (2, 4), (30, 18), (None, 12))
        ]
        return ("17 " + " ".join(f"{a} 3" for a in ids) + "\n").encode()
    us, them = 15, 15 << 60
    walls = (2**64 - 1) ^ (us | them | (1 << 8))
    return f"17 {us} {them} {walls} 8 4 4096 2\n".encode()


def zeros(batch):
    scores = bytearray()
    for tree, seq, n, row in wire.ROW.iter_unpack(batch.tokens[wire.BATCH.size :]):
        scores.extend(wire.ROW.pack(tree, seq, n, row))
        scores.extend(bytes(4 * (1 + n)))
        scores.extend(struct.pack("<f", -1e9) * (batch.width - n))
    return batch.reply(batch.ids, scores)


class WireTests(unittest.TestCase):
    def test_bad_frames_and_stale_jobs(self):
        for frame in (
            b"x",
            wire.FRAME.pack(2, b"G", 1) + b"1",
            wire.FRAME.pack(0, b"G", 2),
            wire.FRAME.pack(wire.MAX_BYTES + 1, b"G", 1),
        ):
            with self.assertRaises(ValueError):
                wire.receive(io.BytesIO(frame), 1)

    def test_unexpected_end_or_trailing_bytes(self):
        model = weights("ataxx")
        layout = wire.Layout.inspect(model, "ataxx")
        stream = io.BytesIO()
        wire.send(stream, b"K", 1, layout.descriptor())
        wire.send(stream, b"A", 1, b"result")
        wire.send(stream, b"D", 1, wire.NUMBER.pack(1))
        wire.send(stream, b"Z", 1, b'{"wire":{"batches":0}}')
        valid = stream.getvalue()
        with patch("training.wire.secrets.randbelow", return_value=0):
            for data in (valid[:-1], valid + b"x", valid + valid):
                with self.assertRaises(ValueError):
                    wire.exchange(
                        io.BytesIO(data),
                        io.BytesIO(),
                        model,
                        "ataxx",
                        [b"job"],
                        8,
                        zeros,
                        lambda _: None,
                        lambda: None,
                    )

    def test_unrelated_output_cannot_renew_deadlines(self):
        with self.assertRaises(TimeoutError):
            monitor(
                [
                    sys.executable,
                    "-S",
                    "-c",
                    "import os,time;os.read(0,16);[(os.write(1,b'log'),time.sleep(.02)) for i in range(100)]",
                ],
                0.5,
            )

    def test_watchdog_bounds_stalls_and_drains_logs(self):
        base = [sys.executable, "-S", "-c"]
        monitor(
            base + ["import sys;sys.stdin.buffer.read(1);sys.stderr.write('x'*200000)"],
            5,
        )
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            monitor(base + ["import time;time.sleep(60)"], 0.5)
        self.assertLess(time.monotonic() - started, 10)
        with self.assertRaises(RuntimeError):
            monitor(base + ["import sys;sys.stdin.buffer.read(1);sys.exit(3)"], 5)


@unittest.skipUnless(
    all(command(g).is_file() for g in ("ataxx", "amazons")),
    "build both reanalysis examples",
)
class LiveTests(unittest.TestCase):
    def run_worker(self, game, evaluate, *, wrong_model=False, jobs=None):
        model = weights(game)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_bytes(model)
            cmd = [command(game), path, "--remote", "8", "16", "64", "5000", "check"]
            if jobs:
                cmd[-1] = "run"
            with subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as worker:
                from threading import Timer

                deadline = Timer(10, worker.kill)
                deadline.start()
                try:
                    out = []
                    if wrong_model:
                        model = model[:-1] + b"1"
                    summary = wire.exchange(
                        worker.stdout,
                        worker.stdin,
                        model,
                        game,
                        jobs or [b" " * 131072 + history(game), history(game)],
                        8,
                        evaluate,
                        out.append,
                        lambda: None,
                    )
                    self.assertEqual(worker.wait(timeout=5), 0)
                    self.assertGreater(summary["wire"]["checked"], 0)
                    self.assertEqual(len(out), 2)
                    for data in out:
                        length, gid = struct.unpack_from("<IQ", data)
                        self.assertEqual((length, gid), (len(data) - 4, 17))
                finally:
                    deadline.cancel()
                    if worker.poll() is None:
                        worker.kill()

    def test_large_windows_and_final_tail(self):
        for game in ("amazons", "ataxx"):
            self.run_worker(game, zeros)
            with self.assertRaises(ValueError):
                self.run_worker(game, zeros, wrong_model=True)

    def test_reverse_two_predictions_with_identical_policy_indices(self):
        def swap(batch):
            self.assertEqual(batch.rows, 2)
            middle = len(batch.ids) // 2
            self.assertEqual(batch.ids[:middle], batch.ids[middle:])
            self.assertNotEqual(batch.boards[:64], batch.boards[64:])
            data = zeros(batch)
            start = wire.BATCH.size + len(batch.ids)
            half = (len(data) - start) // 2
            return data[:start] + data[start + half :] + data[start : start + half]

        lines = []
        for game, them in [(17, 15 << 60), (18, 15 << 56)]:
            walls = (2**64 - 1) ^ (15 | them | (1 << 8))
            lines.append(f"{game} 15 {them} {walls} 8 1 4096 0\n".encode())
        with self.assertRaises(ValueError):
            self.run_worker("amazons", swap, jobs=[b"".join(lines)])

    def test_bad_batch_identity_policy_and_floats(self):
        def corrupt(batch):
            data = bytearray(zeros(batch))
            first = wire.BATCH.size
            scores = first + len(batch.ids) + wire.ROW.size
            if fault == "order":
                data[first : first + 4] = (
                    data[first + 2 : first + 4] + data[first : first + 2]
                )
            elif fault == "rows":
                i = scores - wire.ROW.size
                j = i + wire.ROW.size
                k = j + wire.ROW.size
                data[i:k] = data[j:k] + data[i:j]
            elif fault == "nan":
                struct.pack_into("<f", data, scores + 4, float("nan"))
            elif fault == "value":
                struct.pack_into("<f", data, scores, 1.1)
            elif fault == "sequence":
                data[scores - 8] ^= 1
            elif fault == "generation":
                data[scores - 16] ^= 1
            elif fault == "missing":
                data.pop()
            elif fault == "padding":
                struct.pack_into("<f", data, len(data) - 4, 0.0)
            else:
                data.extend(b"x")
            return data

        for fault in (
            "order",
            "rows",
            "nan",
            "value",
            "sequence",
            "generation",
            "missing",
            "extra",
            "padding",
        ):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.run_worker("amazons", corrupt)
