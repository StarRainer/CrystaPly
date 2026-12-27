"""Cross-check teacher game logs and real checkpoint-to-Rust inference."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from arena import capture, teacher
from training.test_inference import HAS_TORCH
from training.test_wire import EXAMPLES, command, history

WORKER = EXAMPLES / ("ataxx_teacher.exe" if os.name == "nt" else "ataxx_teacher")


class TeacherTests(unittest.TestCase):
    def test_results_are_from_the_teachers_seat(self):
        book = ["0 0 2 0,0 6 2 4,2 0 4 0,2 4 4 2"]
        game = b"0 0 1 normal;0 4 0 5 1 320 1 1 0\n0 1 -1 normal;1 4 0 5 1 360 1 1 0\n"
        result = teacher.verify(book, game, 1)
        self.assertEqual(result["black"], [1, 0, 0])
        self.assertEqual(result["white"], [0, 0, 1])
        self.assertEqual(result["distinct_complete_histories"], 1)
        self.assertEqual(result["teacher"]["evaluations"], 1)
        for bad in (
            game.splitlines()[0],
            game.replace(b"0 1 -1", b"0 1 1"),
            game.replace(b"0 1 -1", b"0 0 -1"),
            game.replace(b"320", b"-1"),
            game.replace(b"320 1", b"320 2"),
            game.replace(b"5 1", b"6 6"),
        ):
            with self.assertRaises(ValueError):
                teacher.verify(book, bad, 1)

    def test_timeouts_and_illegal_turns_lose_for_the_responsible_side(self):
        game = b"0 0 -1 timeout;0 0 0 1 0 1000000 0 1 0\n0 1 1 illegal;1 3 3 2 3 10 1 1 0\n"
        result = teacher.verify(["-"], game, None)
        self.assertEqual(
            result["faults"], {"teacher_timeout": 1, "opponent_illegal": 1}
        )
        for bad in (
            game.replace(b"1000000", b"999999"),
            game.replace(b"1 illegal", b"-1 illegal"),
        ):
            with self.assertRaises(ValueError):
                teacher.verify(["-"], bad, None)
        with self.assertRaises(ValueError):
            teacher.verify(["-"], game, 2)

    def test_archive_rejects_corrupt_evidence_and_isolates_forfeits(self):
        from training.ataxx import ENTRY, TURN, turns
        from training.targets import SEARCH

        book = ["0 0 2 0,0 6 2 4,2 0 4 0,2 4 4 2"]
        log = (
            b"0 0 1 normal;0 4 0 5 1 320 1 1 0\n0 1 1 timeout;1 4 0 5 1 1000000 1 1 0\n"
        )
        teacher.verify(book, log, None)
        actions = teacher.replay(book[0]).moves
        played = capture.action(4, 0, 5, 1)

        def evidence(n, move=played):
            data = TURN.pack(move, len(actions))
            data += SEARCH.pack(1.0, 2**32 - 1, 1 if n else 2, played)
            data += b"".join(ENTRY.pack(a, n if a == played else 0) for a in actions)
            return capture.FRAME.pack(0, len(data)) + data

        def archive(blob, raw=log):
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            out = Path(tmp.name)
            (out / "search.part").write_bytes(blob)
            (out / "games.txt").write_bytes(raw)
            return out, capture.archive(out, 101, book, raw, None)

        valid = evidence(1)
        with self.assertRaisesRegex(ValueError, "capacity"):
            archive(valid, log.replace(b"320 1 1 0", b"320 1 1 1"))
        frame = bytearray(evidence(0)[capture.FRAME.size :])
        SEARCH.pack_into(frame, TURN.size, 0.0, 2, 2, played)
        with self.assertRaisesRegex(ValueError, "early search stop"):
            capture.checked_turns(book[0], ["0 4 0 5 1 320 0 1 0"], frame, 2)
        self.assertFalse(
            capture.checked_turns(book[0], ["0 4 0 5 1 320 0 1 1"], frame, 2)[2]
        )
        out, report = archive(valid)
        self.assertEqual(report["forfeits"], [102])
        self.assertEqual(report["turns"], {"teacher": 1, "opponent": 0})
        rows = list(turns(out / "targets.bin"))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[-1][0], 101)
        self.assertEqual(rows[-1][-1].budget, 1)
        self.assertEqual(rows[-1][-1].best_action, played)
        for bad in (
            valid[:-1],
            valid + valid,
            valid[:4],
            bytes([1]) + valid[1:],
            evidence(2),
            evidence(1, played + 1),
        ):
            with self.assertRaises(ValueError):
                archive(bad)
        out, report = archive(evidence(0), log.replace(b"320 1", b"320 0"))
        self.assertEqual(report["games"], 0)
        self.assertIn("unvisited-101.raw", report["unvisited"])
        self.assertEqual(list(turns(out / "targets.bin")), [])

    def test_timing_cannot_include_competing_roots_or_reference_checks(self):
        args = "--worker w --checkpoint c --opponent b --openings o --out d --time-ms 10".split()
        for extra in (["--batch-size", "2"], ["--check-inference"], ["--visits", "2"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                teacher.main(args + extra)

    def check_archive(self, out, report, first_id):
        from training.ataxx import turns

        info = report["targets"]
        self.assertEqual(
            report["sha256"]["openings"], teacher.digest(out / "openings.txt")
        )
        self.assertEqual(info["first_id"], first_id)
        self.assertEqual(info["sha256"], teacher.digest(out / "targets.bin"))
        self.assertEqual(info["log_sha256"], teacher.digest(out / "games.txt"))
        self.assertFalse((out / "search.part").exists())
        self.assertEqual(
            info["games"] + len(info["forfeits"]) + len(info["unvisited"]), 4
        )
        if report["visits"]:
            self.assertEqual(info["games"], 4)
            for side in ("teacher", "opponent"):
                self.assertEqual(info["turns"][side], report["result"][side]["turns"])
        for game, ply, played, _, target in turns(out / "targets.bin"):
            self.assertTrue(first_id <= game < first_id + 4)
            if target is None:
                self.assertEqual((game - first_id) // 2, 1)
                self.assertEqual(ply, 0)
            else:
                self.assertEqual(played, target.best_action)
                self.assertEqual(target.budget, report["visits"] or sum(target.visits))

    @unittest.skipUnless(WORKER.is_file(), "build ataxx_teacher")
    def test_native_matches_need_no_tensor_runtime(self):
        from training.test_wire import weights

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "weights.bin"
            model.write_bytes(weights("ataxx"))
            book = root / "openings"
            book.write_bytes(b"-\r\n0 0 1 0")
            args = [
                "--worker",
                str(WORKER),
                "--native",
                str(model),
                "--opponent",
                str(model),
                "--openings",
                str(book),
            ]
            for name, flag in (("fixed", "--visits"), ("timed", "--time-ms")):
                out = root / name
                with redirect_stdout(io.StringIO()):
                    teacher.main(
                        [*args, "--out", str(out), flag, "2", "--record-targets", "81"]
                    )
                report = json.loads((out / "report.json").read_bytes())
                self.assertEqual(report["backend"], "cpu")
                self.check_archive(out, report, 81)
                if name == "fixed":
                    plain = root / "plain"
                    with redirect_stdout(io.StringIO()):
                        teacher.main([*args, "--out", str(plain), flag, "2"])
                    self.assertFalse((plain / "targets.bin").exists())

                    def history(path):
                        return [
                            [
                                move.split()[:5] + move.split()[6:]
                                for move in row.split(";")
                            ]
                            for row in (path / "games.txt").read_text().splitlines()
                        ]

                    self.assertEqual(history(out), history(plain))
                self.assertEqual(report["result"]["pairs"], 2)
                self.assertEqual(report["result"]["faults"], {})
                if name == "fixed":
                    self.assertEqual(report["result"]["distinct_complete_histories"], 2)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                teacher.main(
                    [*args, "--out", "unused", "--visits", "1", "--backend", "cuda"]
                )

    @unittest.skipUnless(
        HAS_TORCH and WORKER.is_file(), "build ataxx_teacher and install torch"
    )
    def test_wide_export_matches_both_native_predictors(self):
        import torch
        from training.export import export_native
        from training.fit import Net
        from training.parity import compare

        for game, inputs, name in (
            ("ataxx", 8, "ataxx_infer"),
            ("amazons", 16, "infer"),
        ):
            worker = EXAMPLES / (name + WORKER.suffix)
            if not worker.is_file():
                self.skipTest("build the inference examples for both games")
            with self.subTest(game=game), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                torch.manual_seed(233)
                model = Net(128, 1, inputs, game=game, context=True)
                torch.nn.init.uniform_(model.context[0].weight, -0.01, 0.01)
                torch.save(model.state_dict(), root / "best.pt")
                export_native(root / "best.pt", root / "best.bin")
                with redirect_stdout(io.StringIO()):
                    compare(worker, root)
                self.check_native_batch(game, root / "best.bin")

    def check_native_batch(self, game, model):
        from training.annotations import decode

        # Exercise a partial second tile with distinct positions, including
        # both queen moves and shots, and compare every label except timing.
        if not command(game).is_file():
            self.skipTest("build the reanalysis examples")
        rows = history(game).split(b" ", 1)[1]
        games = 4 if game == "ataxx" else 10
        data = b"".join(f"{i} ".encode() + rows for i in range(1, games + 1))

        def replay(*args):
            result = subprocess.run(
                [command(game), model, *args],
                input=data,
                capture_output=True,
                check=True,
            )
            if args:
                self.assertIn("20", json.loads(result.stderr)["batch_sizes"])
            return {
                key: replace(row, elapsed_ns=0)
                for key, row in decode(result.stdout, game).items()
            }

        original = replay()
        self.assertEqual(len(original), 20)
        self.assertEqual(original, replay("--batch-cpu", "20", "20", "64", "fixed"))

    @unittest.skipUnless(
        HAS_TORCH and WORKER.is_file(), "build ataxx_teacher and install torch"
    )
    def test_teacher_worker(self):
        import torch
        from training.fit import Net, export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = Net(16, 1, 8, game="ataxx", context=True)
            for p in model.parameters():
                torch.nn.init.zeros_(p)
            torch.save(model.state_dict(), root / "best.pt")
            export(model, root / "best.bin")
            (root / "book").write_text("-\n0 0 1 0\n", encoding="ascii")
            args = [
                "--worker",
                str(WORKER),
                "--checkpoint",
                str(root / "best.pt"),
                "--opponent",
                str(root / "best.bin"),
                "--openings",
                str(root / "book"),
            ]
            for budget, name in (
                (["--visits", "2", "--batch-size", "4", "--check-inference"], "fixed"),
                (["--time-ms", "2"], "timed"),
            ):
                out = root / name
                with redirect_stdout(io.StringIO()):
                    teacher.main(
                        [*args, "--out", str(out), *budget, "--record-targets", "141"]
                    )
                report = json.loads((out / "report.json").read_bytes())
                self.check_archive(out, report, 141)
                result = report["result"]
                self.assertEqual(result["pairs"], 2)
                self.assertEqual(report["wire"]["roots"], result["teacher"]["turns"])
                if name == "fixed":
                    self.assertEqual(result["distinct_complete_histories"], 2)
                    self.assertEqual(report["wire"]["max_logit_error"], 0)
                    self.assertEqual(
                        report["wire"]["checked"], result["teacher"]["evaluations"]
                    )
                else:
                    self.assertEqual(report["wire"]["checked"], 0)
                    self.assertEqual(set(report["scheduler"]["batch_sizes"]), {"1"})
