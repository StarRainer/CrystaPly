"""Protocol failures and paired inference on synthetic evidence."""

from math import comb, exp
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from arena.duel import audit, opening, play, winner
from arena.paired import Evidence, score_pair, summarize
from arena.referee import CAP, MARKER, Player
from games.ataxx.verify import Board, play_move
from training.test_wire import weights


def fake(source):
    return [sys.executable, "-S", "-c", "import sys,time,os;" + source]


class ModelTests(unittest.TestCase):
    def test_bad_shared_model_never_starts_a_series(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.bin"
            output = Path(tmp) / "games"
            for game, other in (("ataxx", "amazons"), ("amazons", "ataxx")):
                cmd = [
                    sys.executable,
                    "-S",
                    "-m",
                    "arena.duel",
                    game,
                    sys.executable,
                    sys.executable,
                    output,
                    "--seed",
                    "1",
                    "--pairs",
                    "1",
                    "--time-ms",
                    "10",
                    "--timeout-ms",
                    "200",
                ]
                for data, reason in [
                    (None, b"--model"),
                    (weights(other), b"Unsupported model"),
                    (
                        weights(game)[:-4] + struct.pack("<f", float("nan")),
                        b"Non-finite",
                    ),
                ]:
                    if data is not None:
                        model.write_bytes(data)
                    args = cmd if data is None else [*cmd, "--model", model]
                    result = subprocess.run(args, capture_output=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(output.exists())


class ClockTests(unittest.TestCase):
    def test_blocked_write_and_partial_reply_share_a_deadline(self):
        for body in (
            "time.sleep(5)",
            "sys.stdin.readline();os.write(1,b'0 0 1 1\\n');time.sleep(5)",
        ):
            proc = Player(fake(body), os.environ, 0, True)
            start = time.perf_counter()
            try:
                self.assertIsNone(proc.request("x" * 1_000_000 + "\n", 300))
            finally:
                proc.close()
            self.assertEqual(proc.fault["reason"], "timeout")
            if body.startswith("sys.stdin"):
                self.assertTrue(proc.calls[0]["raw"])
            self.assertLess(time.perf_counter() - start, 4)

    def test_response_during_blocked_write_is_unauthorized(self):
        raw = f"0 0 1 1\n{MARKER}\n".encode()
        proc = Player(
            fake(f"os.write(1,{raw!r});time.sleep(.2);sys.stdin.buffer.read(1000000)"),
            os.environ,
            0,
            True,
        )
        try:
            self.assertIsNone(proc.request("x" * 1000000, 2000))
        finally:
            proc.close()
        self.assertEqual(proc.fault["reason"], "unsolicited")

    def test_reply_can_precede_writer_rescheduling(self):
        from arena.evidence import inspect_call

        raw = b"0 0 1 1\n"
        call = dict(
            request="1\n",
            raw=raw.hex(),
            seat=0,
            started=1,
            deadline=1000,
            writes=[[2, 1], [9, 1]],
            allowed=3,
            sent=9,
            ended=5,
            chunks=[[5, len(raw)]],
            persistent=False,
        )
        inspect_call(call, None, None)
        call["allowed"] = 6
        with self.assertRaises(ValueError):
            inspect_call(call, None, None)

    def test_early_or_late_unsolicited_response(self):
        for early in [True, False]:
            valid = f"0 0 1 1\n{MARKER}\n"
            code = (
                ""
                if early
                else f"sys.stdin.readline();print({valid!r},end='',flush=True);time.sleep(.1);"
            )
            p = Player(
                fake(code + "print('early',flush=True);time.sleep(5)"),
                os.environ,
                1,
                True,
            )
            try:
                if not early:
                    self.assertEqual(p.request("1\n", 1500), "0 0 1 1")
                with p.condition:
                    self.assertTrue(p.condition.wait_for(lambda: p.fault, timeout=2))
                self.assertEqual(
                    p.fault["reason"], "unsolicited" if early else "extra_output"
                )
            finally:
                p.close()

    def test_faults_are_losses_and_persist_bounded_evidence(self):
        for text, expected in [
            ("0 0 9 9\n" + MARKER + "\n", "illegal"),
            ("0 0 1 1\nbad\n", "marker"),
            ("0 0 1 1\n" + MARKER + "\n" + MARKER + "\n", "extra_output"),
            (("0 0 1 1\n" + MARKER + "\n") * 2, "extra_output"),
            ("0" * 9000, "output_limit"),
            ("", "exit"),
            ("partial", "timeout"),
        ]:
            code = "sys.stdin.readline();sys.stdin.readline();"
            if text:
                code += f"sys.stdout.write({text!r});sys.stdout.flush();"
                code += (
                    "time.sleep(5)" if expected == "timeout" else "sys.stdin.readline()"
                )
            players = [(fake(code), os.environ, True)] * 2
            game = play("ataxx", players, [], 0, 0, 700)
            self.assertEqual((game["winner"], game["fault"]["reason"]), (1, expected))
            self.assertLessEqual(len(game["calls"][0]["raw"]), 2 * CAP)
            audit(game)
            game["winner"] = 0
            with self.assertRaises(ValueError):
                audit(game)

    def test_cannot_turn_a_valid_response_into_a_forfeit(self):
        code = f"sys.stdin.readline();sys.stdin.readline();print('0 0 9 9');print({MARKER!r},flush=True);sys.stdin.readline()"
        game = play("ataxx", [(fake(code), os.environ, True)] * 2, [], 0, 0, 1000)
        audit(game)
        call = game["calls"][0]
        call["raw"] = call["raw"].replace(b"9 9".hex(), b"1 1".hex())
        with self.assertRaises(ValueError):
            audit(game)
        game["fault"] = game["exits"][0]["fault"] = dict(
            seat=0, reason="timeout", at=call["deadline"]
        )
        game["exits"][0]["closed"] = call["deadline"] + 1
        with self.assertRaises(ValueError):
            audit(game)

    def test_accepted_frame_cannot_substantiate_a_process_fault(self):
        from arena.evidence import inspect_sessions

        raw = b"0 0 1 1\\n"
        call = dict(
            seat=0,
            session=1,
            fresh=True,
            request="1\\n",
            raw=raw.hex(),
            started=1,
            deadline=1000,
            writes=[[2, 1], [4, 1]],
            allowed=3,
            sent=4,
            ended=5,
            chunks=[[5, len(raw)]],
            persistent=False,
            accepted=True,
        )
        for reason in ["timeout", "unknown", "marker", "extra_output"]:
            fault = dict(reason=reason, at=6, seat=0)
            evidence = dict(
                calls=[call],
                exits=[
                    dict(seat=0, session=1, closed=9, code=0, requests=1, fault=fault)
                ],
                fault=fault,
            )
            with self.assertRaises(ValueError):
                inspect_sessions(evidence)

    def test_terminal_ataxx_opening_is_redrawn_for_both_seats(self):
        # The first four moves drawn with this seed eliminate all black stones.
        moves = opening("ataxx", 4, 5481)
        self.assertEqual(moves, opening("ataxx", 4, 5481))
        self.assertEqual(len(moves), 4)
        board = Board()
        for ply, move in enumerate(moves):
            self.assertTrue(play_move(board, ply % 2, move))
            self.assertIsNone(board.outcome)
        self.assertEqual(
            opening("ataxx", 4, 11), ["6 6 4 5", "0 6 2 5", "0 0 1 2", "2 5 0 3"]
        )

    def test_terminal_score_and_openings(self):
        for name in ("ataxx", "amazons"):
            self.assertEqual(opening(name, 4, 11), opening(name, 4, 11))
        b = Board()
        for result, black_wins in ((0, 0), (1, None), (2, 1)):
            b.outcome = result
            self.assertEqual(winner("ataxx", b, 1), black_wins)


class StatisticsTests(unittest.TestCase):
    def test_sequential_crossings_and_counterexample(self):
        e = Evidence()
        for i in range(163):
            e.add(0.5)
            if i == 99:
                self.assertAlmostEqual(exp(e.log_value(0.48)), 9.68, delta=0.01)
            if i == 161:
                self.assertLess(exp(e.log_value(0.48)), 80)
            self.assertGreater(e.log_value(0.48), e.log_value(0.50))
        self.assertEqual(e.crossings, {0.48: 163})
        self.assertAlmostEqual(exp(e.log_value(0.50)), 0.98, delta=0.01)
        mass = sum(comb(100, j) * 0.08**j * 0.92 ** (100 - j) for j in [1, 2, 3])
        self.assertAlmostEqual(mass, 0.0365, delta=0.0001)
        for j, low in [(1, 0.4925), (2, 0.4875), (3, 0.4825)]:
            test = Evidence()
            for x in [0.25] * j + [0.5] * (100 - j):
                test.add(x)
            self.assertFalse(test.crossings)
            tail = 0
            for k in range(100, -1, -1):
                tail += comb(100, k) * (j / 100) ** k * (1 - j / 100) ** (100 - k)
                if tail >= 0.025:
                    break
            self.assertEqual(0.5 - k / 400, low)

    def test_missing_or_changed_pair_evidence_invalidates_the_series(self):
        from arena.duel import checked_pairs
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import hashlib

        with TemporaryDirectory() as folder:
            root = Path(folder)
            hashes = {
                name: hashlib.sha256(b"{}").hexdigest()
                for name in ("00000-0.json", "00000-1.json")
            }
            plan = dict(order=[[0, 1]])
            (root / "00000-1.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Missing"):
                list(checked_pairs(root, plan, hashes))
            (root / "00000-0.json").write_bytes(b"{ }")
            with self.assertRaisesRegex(ValueError, "changed"):
                list(checked_pairs(root, plan, hashes))

    def test_strict_order_and_fault_invalidation(self):
        games = [
            dict(
                index=0,
                candidate=i,
                opening=[],
                history=[str(i)],
                winner=i,
                fault=None,
                calls=[],
            )
            for i in (0, 1)
        ]
        for bad in [games[:1], games[::-1], games + [games[1]]]:
            with self.assertRaises(ValueError):
                score_pair(0, bad, [0, 1])
        with self.assertRaises(ValueError):
            score_pair(1, games, [0, 1])
        self.assertEqual(score_pair(0, games, [0, 1]), 1)
        plan = dict(order=[[0, 1]] * 100, confirm=True, superiority=True)
        records = [[g | dict(index=i) for g in games] for i in range(100)]
        report = summarize(records, plan)
        self.assertEqual(report["distinct_openings"], 1)
        self.assertEqual(report["identical_pairs"], 0)
        self.assertEqual(report["repeated_games"], 198)
        self.assertEqual(report["sweeps"], 100)
        self.assertEqual(report["status"], "superior")
        only = summarize(records, plan | dict(superiority=False))
        self.assertEqual(only["status"], "noninferior")
        self.assertNotIn(0.5, only["crossings"])
        self.assertLessEqual(report["crossings"][0.48], report["crossings"][0.5])
        records[-1][-1].update(winner=0, fault=dict(seat=1, reason="timeout"))
        report = summarize(records, plan)
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["complete_games"], 199)
        self.assertEqual(report["crossings"], {})
        self.assertEqual(report["faults"]["candidate_timeout"], 1)
