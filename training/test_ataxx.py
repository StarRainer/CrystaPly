"""Small, reproducible checks for the Ataxx self-play and training contract."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from games.ataxx import verify as rules

HAS_ARRAYS = importlib.util.find_spec("numpy") is not None
if HAS_ARRAYS:
    from training import ataxx as ax
    from training.targets import SEARCH, Proof


def game(number, result=2):
    # Four jumps bring both white stones next to black's winning clone.
    moves = [(0, 2), (42, 30), (2, 4), (30, 18), (None, 12)]
    data = bytearray(ax.GAME.pack(number, len(moves), result))
    us, them = 1 | (1 << 48), (1 << 6) | (1 << 42)
    for src, dst in moves:
        actions = rules.legal(rules.features(us, them), None, False)
        played = rules.index(src, dst)
        data.extend(ax.TURN.pack(played, len(actions)))
        won = src is None
        data.extend(
            SEARCH.pack(float(won), 8, Proof.WIN if won else Proof.UNKNOWN, played)
        )
        other = next(a for a in actions if a != played) if won else None
        for index in actions:
            count = 3 if index == other else int(index == played)
            data.extend(ax.ENTRY.pack(index, count))
        us, them = them, us | (1 << dst)
        if src is not None:
            them ^= 1 << src
    return data


class ReplayTests(unittest.TestCase):
    def test_coordinate_moves_check_source_and_forbid_repeated_transitions(self):
        board = rules.initial_board()
        for bad in ("0 0 7 1", "1 0 1 1", "0 0 3 0", "0 0 1 1 2"):
            self.assertFalse(rules.play_move(board, 0, bad))
        for i, move in enumerate(("0 0 2 0", "6 0 4 0", "2 0 0 0", "4 0 6 0")):
            self.assertTrue(rules.play_move(board, i % 2, move))
        self.assertFalse(rules.play_move(board, 0, "0 0 2 0"))
        self.assertTrue(rules.play_move(board, 0, "0 0 1 0"))

    def test_last_capture_ends_replay(self):
        board = rules.initial_board()
        for i, move in enumerate(
            ("0 0 2 0", "0 6 2 4", "2 0 4 0", "2 4 4 2", "4 0 5 1")
        ):
            self.assertTrue(rules.play_move(board, i % 2, move))
        self.assertEqual(board.outcome, 0)
        self.assertFalse(rules.play_move(board, 1, "6 0 5 0"))


@unittest.skipUnless(HAS_ARRAYS, "install the neural extra for array tests")
class AtaxxTests(unittest.TestCase):
    def test_turns_retain_unlabeled_opening_for_rust_replay(self):
        data = game(0)
        played, count = ax.TURN.unpack_from(data, ax.GAME.size)
        start = ax.GAME.size + ax.TURN.size
        ax.TURN.pack_into(data, ax.GAME.size, played, 0)
        del data[start : start + SEARCH.size + count * ax.ENTRY.size]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "opening.bin"
            path.write_bytes(b"CPAX02\0\0" + data)
            turns = list(ax.turns(path))
            self.assertEqual(turns[0][1:3], (0, played))
            self.assertIsNone(turns[0][-1])
            self.assertEqual([r[1] for r in turns], list(range(5)))
            self.assertEqual(
                list(ax.samples(path)), [(g, p, t) for g, _, _, p, t in turns[1:]]
            )

    def test_cannot_erase_the_proof_of_an_immediate_win(self):
        raw = bytearray(b"CPAX02\0\0" + game(0))
        offset = 8 + ax.GAME.size
        for _ in range(4):
            _, count = ax.TURN.unpack_from(raw, offset)
            offset += ax.TURN.size + SEARCH.size + count * ax.ENTRY.size
        # Leave the winning capture and counts intact, changing only the proof.
        offset += ax.TURN.size
        value, budget, proof, best = SEARCH.unpack_from(raw, offset)
        self.assertEqual(proof, Proof.WIN)
        SEARCH.pack_into(raw, offset, value, budget, Proof.UNKNOWN, best)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing-proof.bin"
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "terminal"):
                ax.make_cache(path)

    def test_proven_loss_must_play_the_recommended_ataxx_action(self):
        data = game(0)
        played, count = ax.TURN.unpack_from(data, ax.GAME.size)
        offset = ax.GAME.size + ax.TURN.size
        actions = rules.Board().moves
        other = next(action for action in actions if action != played)
        SEARCH.pack_into(data, offset, -1, count, Proof.LOSS, other)
        for i, action in enumerate(actions):
            ax.ENTRY.pack_into(
                data, offset + SEARCH.size + i * ax.ENTRY.size, action, 1
            )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loss.bin"
            path.write_bytes(b"CPAX02\0\0" + data)
            with self.assertRaisesRegex(ValueError, "proven loss"):
                list(ax.samples(path))

    def test_search_metadata_preserves_raw_and_corrected_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bin"
            path.write_bytes(b"CPAX01\0\0" + game(0))
            with self.assertRaises(ValueError):
                ax.make_cache(path)
            raw = b"CPAX02\0\0" + game(0)
            path.write_bytes(raw)
            targets = [target for _, _, target in ax.samples(path)]
            self.assertEqual([t.outcome for t in targets], [1, 0, 1, 0, 1])
            self.assertEqual(targets[0].proof, Proof.UNKNOWN)
            self.assertEqual(targets[-1].proof, Proof.WIN)
            self.assertEqual(targets[-1].budget, 8)
            self.assertEqual(sum(targets[-1].visits), 4)
            self.assertEqual(sum(targets[-1].policy_counts), 1)
            self.assertEqual(targets[-1].played_action, targets[-1].best_action)
            path.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                list(ax.samples(path))

    def test_replay_checks_labels_masks_and_whole_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bin"
            magic = b"CPAX02\0\0"
            path.write_bytes(magic + game(0))
            rows = list(ax.records(path))
            self.assertEqual([r[2] for r in rows], [1, 0, 1, 0, 1])
            duplicate = game(0)
            start = ax.GAME.size + ax.TURN.size + SEARCH.size
            duplicate[start : start + 2] = duplicate[start + 6 : start + 8]
            unvisited = game(0)
            ax.TURN.pack_into(unvisited, ax.GAME.size, 1, 16)
            for bad in [game(0, 0), game(0)[:-1], game(0) * 2, duplicate, unvisited]:
                path.write_bytes(magic + bad)
                with self.assertRaises(ValueError):
                    list(ax.records(path))

    def test_symmetries_map_jump_origins_and_destinations(self):
        inverse, mapping = ax.symmetry_tables()
        for rotation, row in enumerate(inverse):
            mapped = row.argsort().tolist()
            self.assertEqual(mapping[rotation, ax.PAD, 0], 18 * 49)
            self.assertEqual(mapping[rotation, :49, 0].tolist(), mapped)
            for src, jumps in enumerate(rules.JUMPS):
                for dst, index in jumps.items():
                    self.assertEqual(
                        mapping[rotation, index, 0],
                        rules.index(mapped[src], mapped[dst]),
                    )

    def test_repeated_pre_conversion_transition_is_masked(self):
        us, them = 1 | (1 << 48), (1 << 6) | (1 << 42)
        planes = rules.features(us, them)
        banned = {(us ^ 5, them)}
        legal = rules.legal(planes, banned, False)
        self.assertNotIn(rules.index(0, 2), legal)
        self.assertIn(rules.index(0, 14), legal)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_training_uses_one_logit_per_move_and_game_disjoint_splits(self):
        import torch
        from training.fit import Net, Shards, distill, export, load_frozen, policy_value

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bin"
            current = Path(tmp) / "current.bin"
            path.write_bytes(b"CPAX02\0\0" + game(0))
            current.write_bytes(b"CPAX02\0\0" + game(1))
            data = Shards([path, current], torch.device("cpu"), game="ataxx")
            self.assertEqual(data.valid.tolist(), list(range(5)))
            self.assertEqual(data.train.tolist(), list(range(5, 10)))
            torch.testing.assert_close(
                data.batch(data.valid, 0), data.batch(data.train, 0)
            )
            x, ids, pad, target, *_ = data.batch(data.train, 3)
            self.assertEqual(x.shape, (5, 8, 7, 7))
            self.assertEqual(target.sum(1).tolist(), [1] * 5)
            model = Net(game="ataxx", context=True).eval()
            output = model(x)
            logits, value = policy_value(output, ids, pad)
            self.assertEqual(output.shape, (5, 18, 7, 7))
            self.assertTrue((logits[pad] < -1e6).all())
            torch.testing.assert_close(value, output[:, 17].mean((1, 2)))
            torch.save(model.state_dict(), path.with_suffix(".pt"))
            teacher = load_frozen(path.with_suffix(".pt"))
            export(teacher, path.with_suffix(".weights"))
            self.assertEqual(path.with_suffix(".weights").read_bytes()[:8], b"CPAXNET2")
            distill(data, teacher, 2, 0.5, 0.5)
            with self.assertRaises(ValueError):
                distill(data, Net(), 2, 0.5, 0.5)
