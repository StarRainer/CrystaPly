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


def weights(game, channels=16, blocks=0):
    magic, head = (b"CPAXNET1", 18) if game == "ataxx" else (b"CPAZNET1", 60)
    residual = blocks * 2 * (9 * channels + 1) * channels
    count = 73 * channels + residual + (channels + 1) * head
    return struct.pack("<8sII", magic, channels, blocks) + bytes(4 * count)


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
    def test_projection_echo_requires_every_byte_in_order(self):
        frame = wire.BATCH.pack(1, 1, 2) + wire.ROW.pack(1, 0, 2, 0)
        frame += struct.pack("<HH", 1, 257) + bytes(64)
        layout = wire.Layout.inspect(weights("ataxx"), "ataxx")
        batch = wire.Batch.parse(frame, layout, 1, 2)
        for wrong in (struct.pack("<HH", 257, 1), struct.pack("<HH", 1, 1)):
            with self.assertRaisesRegex(ValueError, "projection"):
                batch.reply(wrong, bytes(28))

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

    def test_moving_batch_number_cannot_hide_a_stale_leaf(self):
        model = weights("ataxx")
        layout = wire.Layout.inspect(model, "ataxx")
        for sequence in ([0, 2, 2], [0, 3, 1], [1]):
            source = io.BytesIO()
            wire.send(source, b"K", 1, layout.descriptor())
            for i, seq in enumerate(sequence, 1):
                data = wire.BATCH.pack(i, 1, 1) + wire.ROW.pack(1, seq, 1, 0)
                wire.send(source, b"E", 1, data + bytes(2 + 8 * layout.planes))
            source.seek(0)
            with patch("training.wire.secrets.randbelow", return_value=0):
                with self.assertRaisesRegex(ValueError, "Stale"):
                    wire.exchange(
                        source,
                        io.BytesIO(),
                        model,
                        "ataxx",
                        [b"job"],
                        1,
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

    def test_supervisor_death_closes_the_worker_tree(self):
        # A blocked inference process must not outlive its supervisor or
        # leave a subprocess holding a staging file open.
        child = (
            "import sys,time\n"
            "with open(sys.argv[1], 'wb', buffering=0) as f:\n"
            "    for _ in range(300): f.write(b'.'); time.sleep(.05)"
        )
        worker = (
            "import subprocess,sys,time;"
            "from training.supervisor import start_worker;"
            "start_worker();"
            "subprocess.Popen([sys.executable,'-S','-c',sys.argv[1],sys.argv[2]]);"
            "time.sleep(15)"
        )
        supervisor = (
            "import sys;from training.supervisor import monitor;"
            "monitor([sys.executable,'-S','-c',*sys.argv[1:]],10)"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heartbeat"
            with subprocess.Popen(
                [sys.executable, "-S", "-c", supervisor, worker, child, path]
            ) as process:
                try:
                    deadline = time.monotonic() + 6
                    while not path.exists() and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertTrue(path.exists())
                finally:
                    process.kill()
                    process.wait(timeout=3)
            time.sleep(0.5)
            size = path.stat().st_size
            time.sleep(0.5)
            self.assertEqual(path.stat().st_size, size)

    def test_blocked_protocol_and_log_flood(self):
        code = (
            "from training.supervisor import start_worker;"
            "import os,sys,time,subprocess;start_worker();"
            "sys.stderr.buffer.write(b'x'*500000);sys.stderr.flush();"
            "p=subprocess.Popen([sys.executable,'-S','-c',sys.argv[1]],"
            "stdin=subprocess.PIPE,stdout=subprocess.PIPE);"
        )
        for action in ("p.stdout.read(40)", "p.stdin.write(b'X'*1000000)"):
            with self.assertRaises(TimeoutError):
                monitor(
                    [
                        sys.executable,
                        "-S",
                        "-c",
                        code + action,
                        "import os,time;os.write(1,b'partial');time.sleep(10)",
                    ],
                    1,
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
    def run_worker(self, game, evaluate, *, wrong_model=False, jobs=None, model=None):
        if model is None:
            model = weights(game)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_bytes(model)
            cmd = [command(game), path, "--remote", "8", "16", "64", "5000", "check"]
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
                        model = bytearray(model)
                        model[-1] ^= 1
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

    def test_serial_teacher_rejects_logit_overflow(self):
        model = bytearray(weights("amazons"))
        struct.pack_into("<ff", model, len(model) - 60 * 4, 2.4e38, 2.4e38)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher"
            path.write_bytes(model)
            result = subprocess.run(
                [command("amazons"), path],
                input=history("amazons"),
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_large_windows_and_final_tail(self):
        for game in ("amazons", "ataxx"):
            self.run_worker(game, zeros)
            with self.assertRaises(ValueError):
                self.run_worker(game, zeros, wrong_model=True)

    def test_wide_model_handshake_checks_the_last_byte(self):
        model = weights("amazons", channels=128, blocks=29)
        self.assertGreater(len(model), wire.MAX_BYTES)
        with self.assertRaisesRegex(ValueError, "too large"):
            wire.send(io.BytesIO(), b"W", 1, model)
        self.run_worker("amazons", zeros, model=model)
        with self.assertRaisesRegex(ValueError, "Incomplete worker frame"):
            self.run_worker("amazons", zeros, model=model, wrong_model=True)

    def test_worker_checks_handshake_then_enforces_job_and_frame_limit(self):
        model = weights("ataxx")
        descriptor = wire.Layout.inspect(model, "ataxx").descriptor()
        size = len(descriptor) + len(model)
        header = wire.FRAME.pack(size, b"H", 1)
        hello = header + descriptor + model
        ack = wire.FRAME.pack(len(descriptor), b"K", 1) + descriptor
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.write_bytes(model)
            cmd = [command("ataxx"), path, "--remote", "8", "16", "64", "5000", "check"]
            for data, error in (
                (wire.FRAME.pack(size, b"H", 0), b"job"),
                (wire.FRAME.pack(size, b"W", 1), b"handshake"),
                (wire.FRAME.pack(size - 1, b"H", 1), b"handshake"),
                (wire.FRAME.pack(size + 1, b"H", 1), b"handshake"),
                (header + b"?" + descriptor[1:], b"layout"),
                (hello + wire.FRAME.pack(0, b"W", 2), b"job"),
                (hello + wire.FRAME.pack(wire.MAX_BYTES + 1, b"W", 1), b"oversized"),
                (hello + wire.FRAME.pack(wire.MAX_BYTES + 1, b"H", 1), b"oversized"),
            ):
                with self.subTest(header=data[-wire.FRAME.size :]):
                    result = subprocess.run(
                        cmd, input=data, capture_output=True, timeout=5
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                    expected = ack if data.startswith(hello) else b""
                    self.assertEqual(result.stdout, expected)

    def test_amazons_worker_rejects_unchecked_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teacher"
            path.write_bytes(weights("amazons"))
            result = subprocess.run(
                [command("amazons"), path, "--remote", "8", "16", "64", "5000", "run"],
                input=b"",
                capture_output=True,
                timeout=5,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"native inference checks required", result.stderr)

    def test_finite_prediction_outside_reference_tolerance_is_rejected(self):
        def skew(batch):
            data = bytearray(zeros(batch))
            offset = wire.BATCH.size + len(batch.ids) + wire.ROW.size
            struct.pack_into("<f", data, offset, 0.000021)
            return data

        for game in ("amazons", "ataxx"):
            with self.assertRaisesRegex(ValueError, "rejected"):
                self.run_worker(game, skew)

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
