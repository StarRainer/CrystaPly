"""Regression tests for sampling, replay and independently stored search targets."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_ARRAYS = importlib.util.find_spec("numpy") is not None
if HAS_ARRAYS:
    from training import annotations as ann, reanalysis, test_ataxx, test_neural
    from training.targets import SEARCH


def reply(gid=17, phase=0, proof=2, visits=(3, 1), actions=(72, 8)):
    # In the fixture either queen can move to square 8. Reverse the source order.
    data = (
        ann.GAME.pack(gid)
        + ann.DECISION.pack(110, phase, 1000, len(actions))
        + SEARCH.pack(0 if proof == 2 else proof, 24, proof, actions[0])
        + b"".join(ann.ENTRY.pack(a, n) for a, n in zip(actions, visits, strict=True))
    )
    return ann.SIZE.pack(len(data)) + data


@unittest.skipUnless(HAS_ARRAYS, "install the neural extra for reanalysis")
class ReanalysisTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "selfplay.bin"
        self.path.write_bytes(test_neural.RecordTests.search_game())
        self.output = self.path.with_name("search.bin")

    def test_sampling_is_repeatable_and_excludes_openings_and_validation(self):
        self.path.write_bytes(
            b"CPAX02\0\0" + b"".join(test_ataxx.game(i) for i in (1, 2, 20))
        )
        rows = list(ann.decisions(self.path, "ataxx"))
        rows[0] = replace(rows[0], target=None)
        for mode in ("uniform", "stratified"):
            selected = reanalysis.select(rows, 4, mode, 1, 2)
            self.assertEqual(selected, reanalysis.select(rows, 4, mode, 1, 2))
            self.assertEqual(sorted(k[0] for k in selected), [1, 1, 2, 2])
            self.assertNotIn((1, 0, 0), selected)
            with self.assertRaises(ValueError):
                reanalysis.select(rows, 5, mode, 1, 2)

    def test_replay_preserves_original_actions_and_absolute_indices(self):
        rows = list(ann.decisions(self.path, "amazons"))
        self.assertEqual([r.key for r in rows], [(17, 110, 0), (17, 111, 1)])
        expected, batches = reanalysis.requests(
            self.path, "amazons", {rows[0].key}, 2, 3
        )
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].split()[-4:], [b"8", b"24", b"4096", b"0"])
        results = ann.decode(reply(), "amazons")
        self.assertEqual(reanalysis.compare(expected, results, 2, False)["changed"], 1)
        with self.assertRaisesRegex(ValueError, "reproduce"):
            reanalysis.compare(expected, results, 2, True)
        with self.assertRaisesRegex(ValueError, "decision set"):
            reanalysis.compare(expected, {}, 2, False)
        for raw in (reply(proof=-1), reply(actions=(72, 9))):
            with self.assertRaises(ValueError):
                reanalysis.compare(expected, ann.decode(raw, "amazons"), 2, False)

    def test_invalid_worker_replies(self):
        for raw in (
            reply()[:-1],
            reply() + reply(),
            reply(gid=20),
            reply(actions=(8, 8)),
            reply(proof=0),
            reply(proof=1, visits=(0, 1)),
            reply(visits=(25, 0)),
        ):
            with self.assertRaises(ValueError):
                ann.decode(raw, "amazons")

    def test_binding_and_integrity(self):
        info = dict(game="amazons", factor=2, dataset_id=ann.digest(self.path), count=1)
        ann.save(self.output, info, reply())
        with self.assertRaises(FileExistsError):
            ann.save(self.output, info, reply())
        meta, rows = ann.load(self.output)
        self.assertEqual(info, meta)
        args = (self.path, "amazons")
        self.assertEqual(list(ann.aligned(*args, info, rows))[0][0], 0)
        for bad in (dict(info, dataset_id="other"), dict(info, factor=4)):
            with self.assertRaises(ValueError):
                list(ann.aligned(*args, bad, rows))
        with self.assertRaises(ValueError):
            list(ann.aligned(*args, info, ann.decode(reply(phase=1), "amazons")))
        self.output.write_bytes(self.output.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            ann.load(self.output)
