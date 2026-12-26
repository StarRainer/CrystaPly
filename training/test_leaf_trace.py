"""Test the private replay format without a GPU or saved games."""

import hashlib
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from training.leaf_trace import Recorder, load_trace, seal
from training.test_wire import weights, zeros
from training.wire import BATCH, ROW, Batch, Layout


def write_sample(path, game="ataxx", *, last_tree=3, checked=True):
    model = weights(game)
    layout = Layout.inspect(model, game)
    stage = path.with_name("staged")
    order = hashlib.sha256()
    with stage.open("xb") as out:
        record = Recorder(out)
        for i, (window, trees, seq) in enumerate(
            [(1, [1, 2], 0), (1, [2], 4), (2, [last_tree], 0)], 1
        ):
            frame = BATCH.pack(i, len(trees), 1)
            frame += b"".join(ROW.pack(t, seq, 1, j) for j, t in enumerate(trees))
            frame += b"\x01\x00" * len(trees) + bytes(8 * layout.planes * len(trees))
            batch = Batch.parse(frame, layout, i, 2)
            order.update(frame)
            order.update(struct.pack("<III", 2, layout.planes, layout.columns))
            record(window, 100 * i, frame, zeros(batch))
    info = dict(
        game=game,
        model_id=hashlib.sha256(model).hexdigest(),
        worker_id="worker",
        dataset_id="dataset",
        workload_id="search",
        engine_commit="commit",
        backend="torch-cpu",
        scheduler=dict(batch_size=2, check_inference=checked, fixed_shape=False),
        count=3,
        worker_reports=[
            dict(
                wire=dict(batches=3, checked=4 if checked else 0),
                inference=dict(rows=4, layout_digest=order.hexdigest()),
            )
        ],
    )
    try:
        seal(stage, path, info)
    finally:
        # POSIX publishes files by hard link. The staging name still exists.
        stage.unlink(missing_ok=True)
    return model


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trace.bin"

    def test_tail_proof_gaps_windows_and_reply_identity(self):
        for game in ("ataxx", "amazons"):
            with self.subTest(game=game):
                path = self.path.with_name(game)
                model = write_sample(path, game)
                self.assertNotIn(model, path.read_bytes())
                info, requests = load_trace(path, model)
                self.assertEqual(info["rows"], 4)
                self.assertEqual([r.window for r in requests], [1, 1, 2])
                self.assertEqual([r.offset_ns for r in requests], [0, 100, 200])
                batch = Batch.parse(
                    requests[1].frame, Layout.inspect(model, game), 2, 2
                )
                requests[1].check(zeros(batch))
                with self.assertRaisesRegex(ValueError, "prediction"):
                    requests[2].check(zeros(batch))

    def test_reject_tampering_wrong_model_and_overwrite(self):
        model = write_sample(self.path, checked=False)
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_sample(self.path)
        self.assertEqual(original, self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Wrong model"):
            load_trace(self.path, model + b"x")
        for bad in (
            original[1:],
            original[:-1],
            original + b"x",
            original[:100] + bytes(32) + original[132:],
        ):
            self.path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_trace(self.path, model)

    def test_matching_checksum_cannot_hide_stale_tree_or_missing_checks(self):
        model = write_sample(self.path, last_tree=2)
        with self.assertRaisesRegex(ValueError, "Stale"):
            load_trace(self.path, model)
        self.path.unlink()
        model = write_sample(self.path, "amazons", checked=False)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_trace(self.path, model)
