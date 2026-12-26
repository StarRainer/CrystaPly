"""Run the replay harness against deterministic data and large binary frames."""

from argparse import Namespace
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

from training.leaf_bench import benchmark, percentiles
from training.leaf_pipe import drive
from training.leaf_trace import Request
from training.test_inference import HAS_TORCH
from training.test_leaf_trace import write_sample
from training.wire import receive, send


class DriverTests(unittest.TestCase):
    def test_driver_checks_replies_including_window_tails(self):
        source = io.BytesIO()
        send(source, b"G", 42)
        replies = [b"a", b"b", b"c"]
        requests = []
        for i, reply in enumerate(replies):
            requests.append(
                Request(
                    1 + i // 2, i, memoryview(reply), hashlib.sha256(reply).digest()
                )
            )
            send(source, b"R", 42, reply)
        for depth in (1, 2):
            source.seek(0)
            sink = io.BytesIO()
            drive(source, sink, requests, 42, depth)
            sink.seek(0)
            for item in replies:
                self.assertEqual(receive(sink, 42), (b"E", item))
            self.assertEqual(receive(sink, 42), (b"Z", b""))
            self.assertFalse(sink.read())
        data = source.getvalue()
        for bad in (data[:-1], data[:-1] + b"a"):
            with self.assertRaises(ValueError):
                drive(io.BytesIO(bad), io.BytesIO(), requests, 42, 2)

    def test_percentiles_handle_single_batch(self):
        self.assertEqual(percentiles([4]), dict(p50=4, p95=4, p99=4))

    @unittest.skipUnless(HAS_TORCH, "requires neural extra")
    def test_replay_shares_layout_and_drains_between_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.bin"
            model = Path(folder) / "model.bin"
            model.write_bytes(write_sample(trace))
            for depth in (1, 2):
                for mode in ("service", "pipe", "slot"):
                    args = Namespace(
                        trace=str(trace),
                        model=str(model),
                        depth=depth,
                        mode=mode,
                        repeat=2,
                        profile=False,
                        gpu_mib=128,
                        paced=False,
                    )
                    with self.subTest(depth=depth, mode=mode):
                        result = benchmark(args, lambda: None)
                        self.assertEqual(result["trace"]["rows"], 4)
                        self.assertEqual(result["trace"]["windows"], 2)
                        self.assertEqual(result["trace"]["actions"], 4)
                        self.assertEqual(len(result["passes"]), 2)
                        self.assertGreater(result["median_rows_per_second"], 0)
                        for run in result["passes"]:
                            self.assertEqual(run["peak_pending"], depth)
                            self.assertIsNone(run["device_seconds"])
            args.mode = "service"
            args.paced = True
            self.assertTrue(benchmark(args, lambda: None)["paced"])
