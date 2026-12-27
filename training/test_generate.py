"""End-to-end generation without third-party dependencies or private models."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import batching, generate
from training.test_wire import EXAMPLES, weights


def generator(game):
    name = "ataxx_selfplay" if game == "ataxx" else "distill"
    return EXAMPLES / (name + (".exe" if os.name == "nt" else ""))


class GenerationCLI(unittest.TestCase):
    def test_readers_do_not_import_the_generator_cli(self):
        # A fresh interpreter catches a second import during python -m training.generate.
        subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                "import sys\n"
                "from training import annotations, diversity, reanalysis, sampling\n"
                "assert 'training.generate' not in sys.modules",
            ],
            check=True,
        )

    def test_manifest_search_mode_matches_sampler_and_format(self):
        base = dict(model_id="0" * 64, format=2, search="puct")
        forced = dict(base, format=3, forced_playouts=2)
        gumbel = dict(base, format=3, search="gumbel", gumbel=8)
        for valid in (base, forced, gumbel, dict(forced, forced_playouts=2.0**-149)):
            generate.check_source(valid)
        for bad in (
            dict(base, search="gumbel"),
            dict(base, format=3),
            dict(forced, format=2),
            dict(forced, forced_playouts=0),
            dict(forced, forced_playouts=1e-80),
            dict(forced, forced_playouts=2.0**-150),
            dict(gumbel, search="puct"),
            dict(gumbel, gumbel=True),
            dict(gumbel, forced_playouts=2),
            dict(gumbel, reuse_tree=True),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                generate.check_source(bad)

    def test_model_snapshot_checks_game_and_weights_before_launch(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.bin"
            nonfinite = weights("amazons")[:-4] + struct.pack("<f", float("inf"))
            for data, message in (
                (weights("ataxx"), "selected game"),
                (nonfinite, "Non-finite"),
            ):
                model.write_bytes(data)
                with self.assertRaisesRegex(ValueError, message):
                    generate.stage_model(model, tmp, "amazons", generate.digest(model))
                self.assertFalse((Path(tmp) / "teacher.bin").exists())
            model.write_bytes(weights("amazons", channels=128))
            staged = generate.stage_model(model, tmp, "amazons", generate.digest(model))
            self.assertEqual(staged.read_bytes(), model.read_bytes())

    def test_batch_timeout_is_checked_before_search(self):
        from training import reanalysis

        parser = argparse.ArgumentParser()
        generate.add_options(parser)
        args = parser.parse_args(["--backend", "batch-cpu"])
        args.directory = Path("missing")
        args.factor = args.workers = 1
        for timeout in (0, float("nan"), float("inf"), 86401):
            args.timeout = timeout
            with self.assertRaisesRegex(ValueError, "timeout"):
                batching.scheduler_options(args)
            with self.assertRaisesRegex(ValueError, "timeout"):
                reanalysis.run(args)

    def test_failed_batch_generator_reports_its_diagnostic(self):
        parser = argparse.ArgumentParser()
        generate.add_options(parser)
        args = parser.parse_args(["--backend", "batch-cpu"])
        result = subprocess.CompletedProcess([], 7, stderr=b"invalid search window")
        with patch.object(subprocess, "run", return_value=result):
            with self.assertRaisesRegex(ValueError, "exited 7: invalid search window"):
                generate.run_generator(args, ["generator"], {})

    def test_model_is_required_before_launching_a_worker(self):
        with TemporaryDirectory() as tmp:
            for game in ("amazons", "ataxx"):
                destination = Path(tmp) / game
                result = subprocess.run(
                    [
                        sys.executable,
                        "-S",
                        "-m",
                        "training.generate",
                        game,
                        destination,
                        "--generator",
                        generator(game),
                        "--games",
                        "1",
                        "--visits",
                        "1",
                    ],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"--model", result.stderr)
                self.assertFalse(destination.exists())


@unittest.skipUnless(
    all(generator(g).is_file() for g in ("ataxx", "amazons")),
    "build both self-play examples",
)
class GenerationCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def options(self, game="ataxx", backend="cpu"):
        parser = argparse.ArgumentParser()
        generate.add_options(parser)
        args = parser.parse_args(
            ["--backend", backend, "--batch-size", "3", "--active-roots", "4"]
        )
        args.directory = self.root / f"{game}-{backend}"
        args.generator = generator(game)
        args.model = self.root / f"{game}.bin"
        args.model.write_bytes(weights(game))
        args.game = game
        args.start, args.games, args.visits = 18, 7, 3
        args.workers = 2 if backend == "cpu" else 1
        args.deepen, args.sharpen = [12, 2, 2], [6, 3]
        return args


class Generation(GenerationCase):
    def test_both_generators_require_the_correct_model_before_writing(self):
        for game in ("amazons", "ataxx"):
            args = self.options(game)
            args.model = None
            with self.assertRaisesRegex(ValueError, "--model"):
                generate.generate(args)
            self.assertFalse(args.directory.exists())
            wrong = self.root / "wrong.bin"
            wrong.write_bytes(weights("ataxx" if game == "amazons" else "amazons"))
            for extra in ([], [wrong]):
                result = subprocess.run(
                    [args.generator, args.directory, "0", "1", "1", "1", *extra],
                    capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
                if not extra:
                    self.assertIn(b"missing neural model", result.stderr)
                self.assertFalse(args.directory.exists())

    def test_ordered_games_and_complete_targets(self):
        for game in ("amazons", "ataxx"):
            cpu = generate.generate(self.options(game))
            args = self.options(game, "batch-cpu")
            result = generate.generate(args)
            self.assertEqual(cpu["dataset_id"], result["dataset_id"])
            self.assertEqual(cpu["stats"], result["stats"])
            self.assertGreater(result["stats"]["held_out"], 0)
            self.assertGreater(result["stats"]["training"], 0)
            with self.assertRaises(FileExistsError):
                generate.generate(args)

    def test_native_reuse_preserves_every_byte_across_worker_counts(self):
        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.visits = 12
            cold = generate.generate(args)
            args.directory = args.directory.with_name(game + "-reused")
            args.workers = 1
            args.reuse_tree = True
            reused = generate.generate(args)
            self.assertEqual(reused["dataset_id"], cold["dataset_id"])
            self.assertEqual(reused["stats"], cold["stats"])
            report = reused["report"]
            self.assertTrue(reused["reuse_tree"])
            self.assertGreater(report["hits"], 0)
            self.assertGreater(report["inherited"], 0)
            self.assertLess(report["evaluations"], cold["report"]["evaluations"])
            self.assertEqual(
                report["simulations"] + report["inherited"],
                cold["report"]["simulations"],
            )
            self.assertEqual(
                generate.manifest(args.directory / "selfplay.bin", game), reused
            )

    def test_cached_evaluations_preserve_targets_with_and_without_tree_reuse(self):
        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.visits = 12
            cold = generate.generate(args)
            for reuse in (False, True):
                args.reuse_tree = reuse
                args.eval_cache = 128
                args.directory = self.root / f"{game}-cache-{reuse}"
                cached = generate.generate(args)
                self.assertEqual(cached["dataset_id"], cold["dataset_id"])
                self.assertEqual(cached["stats"], cold["stats"])
                report = cached["report"]
                self.assertEqual(report["eval_cache"], args.eval_cache)
                if not reuse:
                    self.assertGreater(report["cache_hits"], 0)
                    self.assertEqual(
                        report["evaluations"] + report["cache_hits"],
                        cold["report"]["evaluations"],
                    )
                with self.assertRaisesRegex(ValueError, "accounting"):
                    generate.inspect_games(
                        args.directory / "selfplay.bin", cached | {"eval_cache": 0}
                    )

    def test_cache_bounds_and_backend_are_checked_before_generation(self):
        for size in (-1, 1025):
            args = self.options()
            args.eval_cache = size
            with self.assertRaisesRegex(ValueError, "evaluation slots"):
                generate.generate(args)
            self.assertFalse(args.directory.exists())
        args = self.options(backend="batch-cpu")
        args.eval_cache = 8
        with self.assertRaisesRegex(ValueError, "native CPU PUCT"):
            generate.generate(args)
        self.assertFalse(args.directory.exists())

    def test_reuse_rejects_batching_and_unverified_generator_reports(self):
        for backend in ("batch-cpu", "torch-cpu", "cuda-graph"):
            args = self.options("amazons", backend)
            args.reuse_tree = True
            with self.assertRaisesRegex(ValueError, "native CPU PUCT"):
                generate.generate(args)
            self.assertFalse(args.directory.exists())

        args = self.options()
        args.reuse_tree = True
        run = generate.run_generator

        def corrupt(*parts):
            report = run(*parts)
            report["inherited"] += 1
            return report

        with patch.object(generate, "run_generator", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "accounting"):
                generate.generate(args)
        self.assertFalse(args.directory.exists())

    def test_reuse_resets_between_games_and_accepts_a_terminal_opening(self):
        args = self.options()
        args.reuse_tree = True
        args.start, args.games = 123, 1
        result = generate.generate(args)
        self.assertEqual(result["stats"]["decisions"], 0)
        self.assertEqual(result["report"]["hits"], 0)
        self.assertEqual(result["report"]["evaluations"], 0)

    def test_shard_without_manifest_never_appears(self):
        args = self.options()

        def crash(shard, _):
            self.assertTrue(shard.is_file())
            self.assertFalse(shard.with_name("manifest.json").exists())
            self.assertFalse(args.directory.exists())
            raise OSError("disk full")

        with patch.object(generate, "inspect_games", side_effect=crash):
            with self.assertRaisesRegex(OSError, "disk full"):
                generate.generate(args)
        self.assertFalse(args.directory.exists())
        generate.generate(args)

    def test_change_and_concurrent_publication_do_not_replace_data(self):
        args = self.options()
        original = generate.inspect_games

        def replace(shard, info):
            stats = original(shard, info)
            args.model.write_bytes(b"other")
            return stats

        with patch.object(generate, "inspect_games", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "changed"):
                generate.generate(args)
        self.assertFalse(args.directory.exists())
        args = self.options()

        def race(shard, info):
            args.directory.mkdir()
            return original(shard, info)

        with patch.object(generate, "inspect_games", side_effect=race):
            with self.assertRaises(FileExistsError):
                generate.generate(args)
        self.assertEqual(list(args.directory.iterdir()), [])

    def test_generation_binds_opening_schedule_and_teacher(self):
        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.deepen = None
            original = generate.generate(args)
            path = args.directory / "selfplay.bin"
            self.assertEqual(original["model_id"], generate.digest(args.model))
            self.assertEqual(original["search"], "puct")
            with self.assertRaisesRegex(ValueError, "budget"):
                generate.inspect_games(path, original | {"deepen": [401, 1, 3]})
            with self.assertRaisesRegex(ValueError, "neural self-play"):
                generate.inspect_games(path, original | {"search": "unknown"})
            for bad in (
                {"model_id": None},
                {"model_id": "x" * 64},
                {"search": "unknown"},
            ):
                path.with_name("manifest.json").write_text(
                    json.dumps(original | bad), encoding="utf8"
                )
                with self.assertRaisesRegex(ValueError, "Manifest"):
                    generate.manifest(path, game)

    def test_sampling_cannot_reorder_the_original_search_actions(self):
        from training.targets import SEARCH
        from training import records, ataxx

        for game in ("amazons", "ataxx"):
            args = self.options(game)
            args.start = 0  # no random moves for this seed
            info = generate.generate(args)
            path = args.directory / "selfplay.bin"
            data = bytearray(path.read_bytes())
            header = (
                records.HEADER.size
                if game == "amazons"
                else ataxx.GAME.size + ataxx.TURN.size
            )
            offset = 8 + header + SEARCH.size
            left = data[offset : offset + 6]
            data[offset : offset + 6] = data[offset + 6 : offset + 12]
            data[offset + 6 : offset + 12] = left
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "action order"):
                generate.inspect_games(
                    path, info | dict(dataset_id=generate.digest(path))
                )

    def test_complete_windows_require_external_root_evaluations(self):
        args = self.options(backend="cuda")
        report = {
            "wire": {"roots": 0},
            "scheduler": {"evaluations": 0, "batch_sizes": {}},
        }
        with self.assertRaisesRegex(ValueError, "root evaluations"):
            generate.check_external(report, 3, args)

    def test_terminal_random_opening_has_no_evaluations(self):
        for count in (1, 2):
            reports = []
            for backend in ("cpu", "batch-cpu"):
                args = self.options(backend=backend)
                args.start, args.games = 123, count
                args.directory = args.directory / str(count)
                reports.append(generate.generate(args))
            cpu, batched = reports
            self.assertEqual(cpu["dataset_id"], batched["dataset_id"])
            self.assertEqual(cpu["stats"], batched["stats"])
            self.assertEqual(batched["stats"]["decisions"] == 0, count == 1)
            scheduler = batched["report"]["scheduler"]
            self.assertEqual(scheduler["evaluations"] == 0, count == 1)
            with self.assertRaisesRegex(ValueError, "accounting"):
                batching.check_scheduler(scheduler, args, 1, 2 - count)

    def test_external_amazons_always_checks_every_leaf(self):
        for backend in batching.REMOTE:
            args = self.options("amazons", backend)
            self.assertFalse(args.check_inference)
            self.assertTrue(batching.scheduler_options(args)["check_inference"])
            report = {
                "wire": {"roots": 1, "checked": 1},
                "scheduler": {
                    "batch_sizes": {"1": 2},
                    "evaluations": 2,
                    "peak_reserved": 128,
                },
            }
            with self.assertRaisesRegex(ValueError, "native inference"):
                generate.check_external(report, 1, args)
            wire = report["wire"]
            wire.update(checked=2, max_value_error=0, max_logit_error=0)
            generate.check_external(report, 1, args)
            for error in (
                {"max_value_error": 2e-5},
                {"max_logit_error": 2e-4},
                {"max_value_error": float("nan")},
            ):
                with self.assertRaisesRegex(ValueError, "error report"):
                    generate.check_external(report | {"wire": wire | error}, 1, args)
            args.game = "ataxx"
            self.assertFalse(batching.scheduler_options(args)["check_inference"])
            args.check_inference = True
            self.assertTrue(batching.scheduler_options(args)["check_inference"])

    def test_zero_search_still_requires_a_complete_report(self):
        args = self.options(backend="cuda")
        empty = {"batch_sizes": {}, "evaluations": 0, "peak_reserved": 0}
        report = {"wire": {"roots": 0}, "scheduler": empty}
        generate.check_external(report, 0, args)
        for invalid in ({}, empty | {"peak_reserved": 1}, empty | {"evaluations": 1}):
            with self.assertRaisesRegex(ValueError, "accounting"):
                generate.check_external(report | {"scheduler": invalid}, 0, args)

    def test_old_worker_cannot_claim_batched_search(self):
        args = self.options(backend="batch-cpu")
        for raw in (
            b"",
            b"{}",
            b'{"batch_sizes":{"2":1},"evaluations":1,"peak_reserved":1024}',
        ):
            with self.assertRaises(ValueError):
                batching.batch_report(raw, args, 1)

    def test_remote_checks_the_full_window_sequence(self):
        args = self.options(backend="cuda")
        with patch.object(generate, "remote", return_value=(b"18 4\n", {})):
            with self.assertRaisesRegex(ValueError, "windows"):
                generate.generate(args)
        self.assertFalse(args.directory.exists())
