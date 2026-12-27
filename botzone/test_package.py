"""Offline tests for the CrystaPly project builder and the protocol smoke checks."""

import json
import os
import struct
import subprocess
import sys
import unittest
import zlib
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from botzone import package, smoke
from games.amazons import verify as amazons
from games.amazons.verify import initial_board, legal_finish
from games.ataxx import verify as ataxx
from training.test_wire import EXAMPLES, weights


def build_inputs(root, game="Ataxx", persistent=True):
    args = Namespace(
        game=game,
        out=root / "build",
        persistent=persistent,
        model=root / "test.bin",
        runtime=root / "runtime.json",
        data_version="trial",
    )
    args.model.write_bytes(weights(game.lower()))
    settings = dict(zip(package.PARAMS, (1, 0, 5)))
    args.runtime.write_text(json.dumps(settings), encoding="utf8")
    return args


def terminal_turns():
    # Both players move to the first empty adjacent square, then shoot back.
    b = initial_board()
    moves = []
    while True:
        k = len(moves) % 2
        step = next(
            (
                (x, y, u, v)
                for x, y in sorted(b[k], reverse=k == 1)
                for u in range(8)
                for v in range(8)
                if max(abs(x - u), abs(y - v)) == 1 and (u, v) not in set.union(*b)
            ),
            None,
        )
        if step is None:
            return moves
        x, y, u, v = step
        b[k].remove((x, y))
        b[k].add((u, v))
        b[2].add((x, y))
        moves.append(dict(seat=k, response=dict(x0=x, y0=y, x1=u, y1=v, x2=x, y2=y)))


class PackageTests(unittest.TestCase):
    def test_local_players_load_the_selected_model_and_play_one_turn(self):
        for game, name, rules in (
            ("amazons", "crystaply-botzone", amazons),
            ("ataxx", "crystaply-ataxx-bot", ataxx),
        ):
            player = EXAMPLES.parent / (name + (".exe" if os.name == "nt" else ""))
            if not player.is_file():
                self.skipTest("build both release players")
            with self.subTest(game=game), TemporaryDirectory() as tmp:
                model = Path(tmp) / "test.bin"
                model.write_bytes(weights(game))
                env = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith("CRYSTAPLY_")
                }
                result = subprocess.run(
                    [player],
                    env=dict(
                        env, CRYSTAPLY_NN_MODEL=str(model), CRYSTAPLY_TIME_MS="10"
                    ),
                    input=f"1\n{rules.FIRST}\n",
                    text=True,
                    capture_output=True,
                    check=True,
                    timeout=5,
                )
                self.assertEqual(len(result.stdout.splitlines()), 1)
                self.assertTrue(
                    rules.play_move(rules.initial_board(), 0, result.stdout)
                )

    def test_terminal_replay(self):
        turns = terminal_turns()
        self.assertTrue(legal_finish(turns, [2, 0]))
        self.assertFalse(legal_finish(turns, [0, 2]))
        self.assertFalse(legal_finish(turns[:-1], [0, 2]))
        turns[-1]["response"] = "0 0 0 0 0 0"
        self.assertFalse(legal_finish(turns, [2, 0]))

    def test_reuse_requires_persistent_policy_search(self):
        for game in package.GAMES:
            with self.subTest(game=game), TemporaryDirectory() as tmp:
                args = build_inputs(Path(tmp), game, persistent=False)
                args.reuse_tree = True
                with self.assertRaisesRegex(ValueError, "persistent PUCT"):
                    package.build(args)
                args.persistent = True
                with patch.object(
                    package, "compile_source", return_value="compiled+persistent"
                ):
                    report = package.build(args)
                self.assertTrue(report["reuse_tree"])
                self.assertNotIn(
                    b"CRYSTAPLY_REUSE_TREE", (args.out / "submission.rs").read_bytes()
                )

    def test_build_descriptor(self):
        with TemporaryDirectory() as tmp:
            args = build_inputs(Path(tmp), "Amazons")
            args.data_version = "demo1"
            out, model, runtime = args.out, args.model, args.runtime
            raw = model.read_bytes()
            settings = dict(zip(package.PARAMS, ("3.3125", 0.0625, 7)))
            settings["CRYSTAPLY_NN_MODEL"] = "PRIVATE_FILE"
            runtime.write_text(json.dumps(settings), encoding="utf8")
            with patch.object(
                package, "compile_source", return_value="compiled+persistent"
            ) as check:
                model.write_bytes(raw[:-4])
                with self.assertRaises(ValueError):
                    package.build(args)
                check.assert_not_called()
                model.write_bytes(raw)
                prepared = package.build(args)
                self.assertEqual(
                    prepared,
                    json.loads((out / "build.json").read_text(encoding="utf8")),
                )
                with self.assertRaises(ValueError):
                    package.build(args)
                check.assert_called_once()
            source = (out / "submission.rs").read_bytes()
            self.assertIn(b"data/amazons/demo1", source)
            self.assertNotIn(raw, source)
            for blob in (source, json.dumps(prepared).encode()):
                self.assertNotIn(b"3.3125", blob)
                self.assertNotIn(b"PRIVATE_FILE", blob)
            stage = out / "data/amazons/demo1"
            body = struct.pack("<4sffQ", b"CPS1", 3.3125, 0.0625, 7)
            expected = body + struct.pack("<I", zlib.crc32(raw + body))
            self.assertEqual((stage / "search.cfg").read_bytes(), expected)
            self.assertEqual((stage / "model.bin").read_bytes(), raw)
            self.assertEqual(
                check.call_args.args,
                (
                    source,
                    {
                        "data/amazons/demo1/model.bin": raw,
                        "data/amazons/demo1/search.cfg": expected,
                    },
                    True,
                    amazons,
                ),
            )
            self.assertEqual(package.digest(source), prepared["sha256"])
            self.assertIn(package.KEEP_ON, source)
            self.assertEqual(len(prepared["storage"]), 2)
            self.assertTrue(prepared["checked"])

    def test_model_settings_version_and_process_mode_are_required(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(package, "compile_source") as check,
        ):
            for game in package.GAMES:
                args = build_inputs(Path(tmp), game)
                for missing in [
                    dict(model=None, runtime=None, data_version=None),
                    dict(model=None),
                    dict(runtime=None),
                    dict(data_version=None),
                    dict(persistent=None),
                ]:
                    with (
                        self.subTest(game=game, missing=missing),
                        patch.multiple(args, **missing),
                        self.assertRaises(ValueError),
                    ):
                        package.build(args)
                self.assertFalse(args.out.exists())
            check.assert_not_called()

    def test_legal_opening(self):
        for move in ("2 0 0 0 1 0", "5 0 5 3 5 0\n", "0 2 3 5 4 4"):
            self.assertTrue(amazons.play_move(initial_board(), 0, move))
        for bad in (
            "",
            "2 7 2 6 2 7",
            "2 0 6 0 6 1",
            "2 0 1 2 1 1",
            "2 0 2 2 2 7",
            "2 0 0 0 0 0",
            "2 0 3 1 8 1",
            "2 0 3 1 4 1\nmore",
        ):
            self.assertFalse(amazons.play_move(initial_board(), 0, bad))

    def test_context_and_wide_model_lengths(self):
        for magic, inputs, extra in (
            (b"CPAZNET1", 8, 0),
            (b"CPAZNET2", 16, 0),
            (b"CPAZNET3", 8, 1),
            (b"CPAZNET4", 16, 1),
        ):
            for width in (16, 24, 32, 48):
                header = struct.pack("<8sII", magic, width, 2)
                stem = (9 * inputs + 1) * width
                body = 4 * (9 * width + 1) * width + 60 * (width + 1)
                projections = extra * 2 * (4 * width * width + 2 * width)
                raw = header + bytes(4 * (stem + body + projections))
                package.validate_model(raw, "Amazons")
                for bad in (raw[:-4], raw + bytes(4)):
                    with self.assertRaises(ValueError):
                        package.validate_model(bad, "Amazons")
        for magic, width, depth in (
            (b"CPAZNET3", 16, 0),
            (b"CPAZNET4", 16, 0),
            (b"CPAZNET5", 16, 0),
            (b"CPAZNET1", 17, 0),
        ):
            with self.assertRaises(ValueError):
                package.validate_model(
                    struct.pack("<8sII", magic, width, depth)
                    + bytes(4 * (73 * width + (width + 1) * 60)),
                    "Amazons",
                )

    def test_nonfinite_weights_are_rejected_before_compilation(self):
        for game in ("Ataxx", "Amazons"):
            model = weights(game.lower())
            for number in (float("nan"), float("inf"), -float("inf")):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    package.validate_model(model[:-4] + struct.pack("<f", number), game)

    def test_native_teacher_weights_are_not_deployment_assets(self):
        for game, magic, head in (
            ("Ataxx", b"CPAXNET1", 18),
            ("Amazons", b"CPAZNET1", 60),
        ):
            weights = bytes(4 * (73 * 128 + 129 * head))
            with self.assertRaises(ValueError):
                package.validate_model(
                    struct.pack("<8sII", magic, 128, 0) + weights, game
                )

    def test_ataxx_model_and_game_isolation(self):
        for magic, depth in [(b"CPAXNET1", 0), (b"CPAXNET2", 1)]:
            size = 73 * 16 + 17 * 18 + depth * (2 * 145 * 16 + 33 * 32)
            raw = struct.pack("<8sII", magic, 16, depth) + bytes(size * 4)
            package.validate_model(raw, "Ataxx")
            with self.assertRaises(ValueError):
                package.validate_model(raw, "Amazons")
            with self.assertRaises(ValueError):
                package.validate_model(raw[:-1], "Ataxx")
        self.assertEqual(package.storage_path("demo", "Ataxx"), "data/ataxx/demo")
        for game, other in (("Amazons", "ataxx"), ("Ataxx", "amazons")):
            source, files = package.bundle(package.ROOT, game)
            self.assertIn("botzone/src/settings.rs", files)
            self.assertIn(f"games/{game.lower()}/src/lib.rs", files)
            self.assertNotIn(f"crystaply_{other}".encode(), source)
            self.assertNotIn(b"include_bytes!", source)

    def test_failed_check_cannot_create_a_bundle(self):
        with TemporaryDirectory() as tmp:
            args = build_inputs(Path(tmp))
            with patch.object(
                package, "compile_source", side_effect=ValueError("bad player")
            ):
                with self.assertRaisesRegex(ValueError, "bad player"):
                    package.build(args)
            self.assertFalse(args.out.exists())

    def test_invalid_storage_inputs(self):
        for name in (
            "",
            ".",
            "..",
            "../x",
            "foo/bar",
            "X:\\tmp",
            "con",
            "foo bar",
            "a" * 49,
        ):
            with self.assertRaises(ValueError):
                package.storage_path(name, "Amazons")
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp) / "runtime.json"
            for values in (
                [],
                [1, 0, 0],
                [True, 0, 5],
                [-1, 0, 6],
                [1, "nan", 7],
                ["1e40", 0, 2],
                [1, 0, 1.5],
                [1, 0, 2**64],
            ):
                runtime.write_text(
                    json.dumps(dict(zip(package.PARAMS, values))), encoding="utf8"
                )
                with self.assertRaises(ValueError):
                    package.search_config(runtime, b"test")

    def test_reject_duplicate_runtime_keys_and_unexpected_options(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            cfg = json.dumps(dict(zip(package.PARAMS, (1, 0, 5))))
            for key in ("CRYSTAPLY_TIME_MS", "unexpected"):
                path.write_text(cfg[:-1] + f', "{key}": 6}}', encoding="utf8")
                with self.assertRaises(ValueError):
                    package.search_config(path, b"test")

    def test_reject_stale_adapter(self):
        with self.assertRaises(ValueError):
            package.configure_protocol(b"old adapter", True)
        source = b"\n".join((package.KEEP_OFF, smoke.MARKER.encode(), package.ENV_MODE))
        for persistent in (False, True):
            result = package.configure_protocol(source, persistent)
            self.assertIn(package.KEEP_ON if persistent else package.KEEP_OFF, result)
            self.assertNotIn(package.ENV_MODE, result)
        with self.assertRaises(ValueError):
            package.configure_protocol(source + package.KEEP_OFF, True)

    def test_both_colors_continuations_and_restarts(self):
        # Check every input, including the complete position after restarting.
        runner = """
import sys
from pathlib import Path
moves = ['2 0 2 1 2 0','2 7 2 6 2 7','2 1 2 2 2 1','2 6 2 5 2 6','2 2 2 3 2 2','2 5 2 4 2 5',
         '2 3 3 3 2 3','2 4 3 4 2 4']
first = '-1 -1 -1 -1 -1 -1'
n = int(input())
prior = [input() for _ in range(2*n-1)]
seat = int(prior[0] != first)
i = 2*(n-1) + seat
assert prior == ([first] if not seat else []) + moves[:i]
assert Path('asset').is_file()
while True:
    print(moves[i])
    print('>>>BOTZONE_REQUEST_KEEP_RUNNING<<<',flush=True)
    line = sys.stdin.readline()
    if not line: break
    assert not Path('asset').exists() and line.strip() == moves[i+1]
    i += 2
"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "asset").write_bytes(b"ok")
            history = smoke.smoke_session(
                [sys.executable, "-c", runner], root, {"asset": b"ok"}
            )
            self.assertEqual(len(history), 8)
            self.assertEqual((root / "asset").read_bytes(), b"ok")
            bad = runner.replace(smoke.MARKER, "bad")
            with self.assertRaisesRegex(ValueError, "Missing keep-running marker"):
                smoke.smoke_session([sys.executable, "-c", bad], root, {"asset": b"ok"})

    def test_early_ataxx_finish_still_checks_both_restarts(self):
        # A clone to the center can capture both remaining opposing stones.
        opening = ["0 0 2 2", "0 6 2 4", "6 6 4 4"]
        for ending in (["2 4 3 3"], ["6 0 4 2", "2 2 3 3"]):
            moves = opening + ending
            with self.subTest(ending=ending), TemporaryDirectory() as tmp:
                root = Path(tmp)
                asset = root / "asset"
                asset.write_bytes(b"ok")
                requests = []
                replies = iter(moves)

                def ask(text):
                    lines = text.splitlines()
                    if len(lines) == 1:
                        self.assertFalse(asset.exists())
                        return next(replies)
                    self.assertTrue(asset.exists())
                    if lines[0] == "1":
                        return next(replies)
                    requests.append(lines)
                    prior = lines[2:] if lines[1] == ataxx.FIRST else lines[1:]
                    self.assertEqual(prior, moves[: len(prior)])
                    return moves[len(prior)]

                with (
                    patch.object(smoke, "session", return_value=nullcontext(ask)),
                    patch.object(smoke, "reject_invalid_restart") as reject,
                ):
                    history = smoke.smoke_session(
                        [], root, {"asset": b"ok"}, rules=ataxx
                    )
                self.assertEqual(history, moves)
                self.assertEqual([r[1] == ataxx.FIRST for r in requests], [True, False])
                self.assertEqual([c.args[3] for c in reject.call_args_list], requests)
                self.assertEqual(asset.read_bytes(), b"ok")

    def test_early_finish_cannot_hide_missing_checks_or_illegal_replies(self):
        moves = ["0 0 2 2", "0 6 2 4", "6 6 4 4", "2 4 3 3"]
        for end, error in [(3, "both live continuations"), (4, "Illegal response")]:
            replies = iter([*moves, ataxx.FIRST])
            with (
                self.subTest(end=end),
                TemporaryDirectory() as tmp,
                patch.object(ataxx, "finished", lambda board: board.ply == end),
                patch.object(
                    smoke, "session", return_value=nullcontext(lambda _: next(replies))
                ),
                patch.object(smoke, "reject_invalid_restart"),
            ):
                root = Path(tmp)
                asset = root / "asset"
                asset.write_bytes(b"ok")
                with self.assertRaisesRegex(ValueError, error):
                    smoke.smoke_session([], root, {"asset": b"ok"}, rules=ataxx)
                self.assertEqual(asset.read_bytes(), b"ok")

    def test_reject_unsolicited_second_move(self):
        code = (
            "import sys; input(); input(); "
            "print(('2 0 2 1 2 0\\n" + smoke.MARKER + "\\n')*2, end='', flush=True); "
            "sys.stdin.read()"
        )
        with (
            TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "Unexpected output"),
        ):
            with smoke.session([sys.executable, "-c", code], Path(tmp), 3) as ask:
                ask("1\n" + amazons.FIRST + "\n")

    def test_negative_checks_require_clean_rejection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = ["2", ataxx.FIRST, "0 0 2 2", "0 6 2 4"]
            for check, args in (
                (smoke.reject_invalid_restart, ([], root, 5, history, ataxx)),
                (package.check_dependencies, ([], root, "1\n", {})),
            ):
                for code, output in (
                    (1, b""),
                    (0, b""),
                    (101, b""),
                    (-11, b""),
                    (1, b"0 0 2 2\n"),
                    (1, b"\n"),
                ):
                    result = subprocess.CompletedProcess([], code, output)
                    with (
                        self.subTest(check=check.__name__, code=code, output=output),
                        patch.object(subprocess, "run", return_value=result),
                    ):
                        if code == 1 and not output:
                            check(*args)
                        else:
                            with self.assertRaises(ValueError):
                                check(*args)

    def test_model_and_config_must_each_be_required(self):
        assets = {"model.bin": b"x", "search.cfg": b"y"}
        for name in assets:
            code = (
                "from pathlib import Path;raise SystemExit(not Path("
                + repr(name)
                + ").exists())"
            )
            with (
                TemporaryDirectory() as tmp,
                self.assertRaisesRegex(ValueError, "Missing model or settings"),
            ):
                package.check_dependencies(
                    [sys.executable, "-c", code], Path(tmp), "1\n", assets
                )
