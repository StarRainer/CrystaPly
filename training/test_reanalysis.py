"""Regression tests for sampling, replay and independently stored search targets."""

from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HAS_ARRAYS = importlib.util.find_spec("numpy") is not None
if HAS_ARRAYS:
    import numpy as np
    from training import (
        annotations as ann,
        reanalysis,
        records,
        test_ataxx,
        test_neural,
    )
    from training.compare_search import compare_search
    from training.generate import generate
    from training.targets import SEARCH, Proof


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

    def test_replacement_during_replay_and_before_publication(self):
        expected = ann.digest(self.path)
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            for limit in (0, 256):
                with self.assertRaisesRegex(ValueError, "Replayed bytes"):
                    list(reanalysis.Replay(self.path, "amazons", limit, expected))

        def changed():
            raise ValueError("input changed")

        with self.assertRaisesRegex(ValueError, "input changed"):
            ann.save(self.output, {}, reply(), verify_inputs=changed)
        self.assertFalse(self.output.exists())

    def test_index_preserves_order_sampling_and_raw_targets(self):
        for game in ("amazons", "ataxx"):
            if game == "ataxx":
                self.path.write_bytes(
                    b"CPAX02\0\0" + b"".join(test_ataxx.game(i) for i in (9, 2, 20))
                )
            source = list(ann.decisions(self.path, game))
            index = reanalysis.Replay(self.path, game)
            self.assertIsNotNone(index.rows)
            self.assertEqual([replace(r, target=r.original()) for r in index], source)
            fallback = reanalysis.Replay(self.path, game, 0)
            self.assertIsNone(fallback.rows)
            for sampling in ("uniform", "stratified"):
                for cap in (None, 1):
                    expected = reanalysis.select(source, 1, sampling, 9, cap)
                    args = (self.path, game, expected, 3, 2)
                    for replay in (index, fallback):
                        self.assertEqual(
                            reanalysis.select(replay, 1, sampling, 9, cap), expected
                        )
                        self.assertEqual(
                            reanalysis.requests(*args, replay=replay),
                            reanalysis.requests(*args),
                        )

    def test_index_matches_annotations_without_preloaded_targets(self):
        replay = reanalysis.Replay(self.path, "amazons")
        rows = ann.decode(reply(), "amazons")
        first = replay.rows[0]
        self.assertEqual(
            list(ann.match_replay(replay, 2, rows)), [(0, first, rows[first.key])]
        )
        with self.assertRaisesRegex(ValueError, "budget"):
            list(ann.match_replay(replay, 1, rows))

    def test_index_validates_even_unsampled_games_and_proofs(self):
        self.path.write_bytes(
            b"CPAX02\0\0" + test_ataxx.game(1) + test_ataxx.game(20)[:-1]
        )
        with self.assertRaises(ValueError):
            reanalysis.Replay(self.path, "ataxx")
        self.path.write_bytes(b"CPAX02\0\0" + test_ataxx.game(7))
        replay = reanalysis.Replay(self.path, "ataxx")
        row = list(replay)[-2]
        target = row.original()
        visits = tuple(int(a == row.played) for a in target.actions)
        changed = ann.Annotation(
            target.actions, visits, 1, target.budget, Proof.WIN, row.played, 1, visits
        )
        with self.assertRaisesRegex(ValueError, "continuation"):
            list(ann.match_replay(replay, 1, {row.key: changed}, {row.key: target}))

    def test_matched_search_comparison(self):
        meta = dict(
            game="amazons", factor=2, dataset_id="shard", model_id="net", count=1
        )
        ann.save(self.output, meta, reply())
        identical = compare_search(self.output, self.output)
        self.assertEqual(identical["different"], 0)
        other = self.output.with_name("other.bin")
        ann.save(other, meta, reply(actions=(8, 72)))
        report = compare_search(self.output, other)
        self.assertEqual(report["mean_tv"], 0.5)
        self.assertEqual(report["choice_fraction"], 1)
        win, loss = [self.path.with_name(name) for name in ("win", "loss")]
        ann.save(win, meta, reply(proof=1))
        ann.save(loss, meta, reply(proof=-1))
        self.assertEqual(compare_search(other, win)["gained"], 1)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            compare_search(win, loss)
        different = self.output.with_name("different.bin")
        ann.save(different, dict(meta, model_id="new"), reply())
        with self.assertRaisesRegex(ValueError, "model_id"):
            compare_search(self.output, different)

    def test_workload_binds_budget_and_phase_but_ignores_order(self):
        rows = {d.key: d.target for d in ann.decisions(self.path, "amazons")}
        identify = reanalysis.workload_digest
        self.assertEqual(identify(rows, 1), identify(dict(reversed(rows.items())), 1))
        self.assertNotEqual(identify(rows, 1), identify(rows, 2))
        changed = rows.copy()
        changed[17, 111, 0] = changed.pop((17, 111, 1))
        self.assertNotEqual(identify(rows, 1), identify(changed, 1))

    def test_native_merge_restores_order_and_rejects_trailing_results(self):
        expected = {(i, 110, 0): None for i in (9, 2, 7)}
        workers = [io.BytesIO(reply(9) + reply(7)), io.BytesIO(reply(2))]
        output = reanalysis.merge_frames(workers, expected)
        self.assertEqual(list(ann.decode(output, "amazons")), list(expected))
        for bad in (reply(7) + reply(9), reply(9), reply(9) + reply(7) + b"x"):
            with self.assertRaises(ValueError):
                reanalysis.merge_frames(
                    [io.BytesIO(bad), io.BytesIO(reply(2))], expected
                )

    def test_short_unproven_search_requires_an_explicit_stop(self):
        partial = ann.decode(reply(), "amazons")
        with self.assertRaisesRegex(ValueError, "Unexplained"):
            reanalysis.check_stops(partial, [{}])
        report = dict(full=1, limited=[[17, 110, 0]])
        self.assertEqual(reanalysis.check_stops(partial, [report]), 1)
        with self.assertRaisesRegex(ValueError, "Invalid memory stop"):
            reanalysis.check_stops(partial, [report, report])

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

    def test_reject_bad_generation_arguments_before_creating_a_directory(self):
        directory = self.path.with_name("new")
        defaults = dict(
            directory=directory,
            start=0,
            games=1,
            workers=1,
            visits=4,
            deepen=None,
            sharpen=None,
        )
        for bad in (
            dict(visits=0),
            dict(workers=0),
            dict(games=0),
            dict(start=2**63),
            dict(deepen=(0, 1, 2**30)),
            dict(sharpen=(0, 0)),
        ):
            with self.assertRaises(ValueError):
                generate(SimpleNamespace(**(defaults | bad)))
            self.assertFalse(directory.exists())

    def test_verify_checks_provenance_before_launching_workers(self):
        model = self.path.with_name("model.bin")
        model.write_bytes(b"teacher")
        args = SimpleNamespace(
            directory=self.path.parent,
            workers=1,
            game="amazons",
            verify=True,
            model=model,
            factor=1,
        )
        info = dict(
            game=args.game,
            format=2,
            dataset_id=ann.digest(self.path),
            model_id=ann.digest(model),
        )
        manifest = self.path.with_name("manifest.json")
        manifest.write_text(json.dumps(info | {"format": 3}), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Manifest"):
            reanalysis.run(args)
        manifest.write_text(
            json.dumps(info | {"root_noise": [0.5, 10]}), encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "clean priors"):
            reanalysis.run(args)
        manifest.write_text(json.dumps(info), encoding="utf8")
        args.factor = 2
        with self.assertRaisesRegex(ValueError, "factor 1"):
            reanalysis.run(args)
        args.factor = 1
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "original neural teacher"):
            reanalysis.run(args)
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Manifest"):
            reanalysis.run(args)

    def test_proof_must_match_the_played_branch_only(self):
        self.path.write_bytes(b"CPAX02\0\0" + test_ataxx.game(17))
        info = dict(game="ataxx", factor=2, dataset_id=ann.digest(self.path))
        before, final = list(ann.decisions(self.path, "ataxx"))[-2:]
        self.assertEqual(final.target.proof, Proof.WIN)
        actions = before.target.actions
        other = next(a for a in actions if a != before.played)
        visits = tuple(int(a in (other, before.played)) for a in actions)

        def check(best):
            policy = tuple(int(a == best) for a in actions)
            row = ann.Annotation(actions, visits, 1, 16, Proof.WIN, best, 1, policy)
            return list(ann.aligned(self.path, "ataxx", info, {before.key: row}))

        with self.assertRaisesRegex(ValueError, "continuation"):
            check(before.played)
        self.assertEqual(len(check(other)), 1)

    def test_unresolved_shot_cannot_hide_a_visited_terminal_win(self):
        raw = bytearray(self.path.read_bytes())
        SEARCH.pack_into(raw, 8 + records.HEADER.size, 0, 12, Proof.UNKNOWN, 8)
        SEARCH.pack_into(
            raw, len(raw) - records.ENTRY.size - SEARCH.size, 0, 6, Proof.UNKNOWN, 4096
        )
        self.path.write_bytes(raw)
        info = dict(game="amazons", factor=2, dataset_id=ann.digest(self.path))
        row = ann.Annotation((4096,), (1,), 0, 12, Proof.UNKNOWN, 4096, 1, (1,))
        with self.assertRaisesRegex(ValueError, "terminal win"):
            list(ann.aligned(self.path, "amazons", info, {(17, 111, 1): row}))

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

    def test_proof_priority_does_not_depend_on_historical_action(self):
        original = next(ann.decisions(self.path, "amazons")).target
        unresolved = ann.decode(reply(), "amazons")[17, 110, 0]
        win = ann.decode(reply(proof=1), "amazons")[17, 110, 0]
        np.testing.assert_equal(ann.mix_policy(original, unresolved, 1), [1, 0])
        np.testing.assert_equal(ann.mix_policy(original, win, 0), [1, 0])
        np.testing.assert_equal(ann.mix_policy(original, win, 0.25), [0, 1])
        draw = ann.decode(reply(proof=0), "ataxx")[17, 110, 0]
        unknown = replace(original, proof=Proof.UNKNOWN)
        np.testing.assert_equal(ann.mix_policy(unknown, draw, 0.5), [0, 1])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "install PyTorch")
    def test_train_only_mixing_preserves_outcomes_and_cache(self):
        from training.fit import Shards

        raw = bytearray(self.path.read_bytes())
        SEARCH.pack_into(raw, 8 + records.HEADER.size, 0, 12, Proof.UNKNOWN, 8)
        validation = bytearray(raw[8:])
        shot = records.HEADER.size + SEARCH.size + 2 * records.ENTRY.size
        for pos in (0, shot):
            ann.GAME.pack_into(validation, pos, 20)
        self.path.write_bytes(raw + validation)
        info = dict(game="amazons", factor=2, dataset_id=ann.digest(self.path), count=1)
        ann.save(self.output, info, reply())
        cache = records.make_cache(self.path)
        before = ann.digest(cache)
        baseline = Shards([self.path], "cpu")
        for fraction in (0, 0.25, 0.5, 1):
            data = Shards(
                [self.path], "cpu", reanalysis=[self.output], policy_mix=fraction
            )
            self.assertEqual(data.annotated, 1)
            for key, original in baseline.data.items():
                start = int(key == "weights" and fraction > 0)
                np.testing.assert_equal(
                    data.data[key][start:].numpy(), original[start:].numpy()
                )
            expected = (1 - fraction) * np.array([2 / 3, 1 / 3]) + fraction * np.array(
                [0.25, 0.75]
            )
            np.testing.assert_equal(
                data.data["weights"][0, :2].numpy(), expected.astype("float16")
            )
        self.assertEqual(before, ann.digest(cache))
        for files, mix in (
            ([], 1),
            ([self.output], None),
            ([self.output], 1.1),
            ([self.output] * 2, 1),
        ):
            with self.assertRaises(ValueError):
                Shards([self.path], "cpu", reanalysis=files, policy_mix=mix)
