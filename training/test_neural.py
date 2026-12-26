"""Training regressions. The metadata-only installation has no ML dependencies."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_ARRAYS = importlib.util.find_spec("numpy") is not None
if HAS_ARRAYS:
    import numpy as np
    from training import records
    from training.targets import SEARCH, Proof


@unittest.skipUnless(HAS_ARRAYS, "install the neural extra for array tests")
class RecordTests(unittest.TestCase):
    def test_large_legacy_game_id_can_be_inspected_but_cannot_be_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.bin"
            path.write_bytes(
                b"CPAZ01\0\0"
                + records.HEADER.pack(2**63, 15, 15 << 60, 0, 64, 1, 1, 0)
                + records.ENTRY.pack(0, 8, 1)
            )
            self.assertEqual(next(records.samples(path))[0], 2**63)
            with self.assertRaisesRegex(ValueError, "signed 64-bit cache range"):
                records.make_cache(path)

    def test_versions_produce_identical_training_arrays_after_proof_correction(self):
        us, them = 15, 15 << 60
        walls = (2**64 - 1) ^ (us | them | (1 << 8))
        with tempfile.TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "old.bin"
            current = Path(tmp) / "new.bin"
            legacy.write_bytes(
                b"CPAZ01\0\0"
                + records.HEADER.pack(17, us, them, walls, 64, 1, 2, 1)
                + records.ENTRY.pack(0, 8, 1)
                + records.ENTRY.pack(1, 8, 0)
                + records.HEADER.pack(17, 270, them, walls, 8, 1, 1, 1)
                + records.ENTRY.pack(64, 0, 1)
            )
            current.write_bytes(self.search_game())
            with (
                np.load(records.make_cache(legacy)) as before,
                np.load(records.make_cache(current)) as after,
            ):
                for field in before.files:
                    np.testing.assert_array_equal(before[field], after[field], strict=True)

    @staticmethod
    def search_game():
        # The only free square is 8. Move there, then shoot back to square 0.
        us, them = 15, 15 << 60
        walls = (2**64 - 1) ^ (us | them | (1 << 8))
        return (
            b"CPAZ02\0\0"
            + records.HEADER_V2.pack(17, us, them, walls, 64, 1, 8, 2)
            + SEARCH.pack(1, 12, Proof.WIN, 8)
            + records.ENTRY.pack(0, 8, 2)
            + records.ENTRY.pack(1, 8, 1)
            + records.HEADER_V2.pack(17, 270, them, walls, 8, 1, 4096, 1)
            + SEARCH.pack(1, 6, Proof.WIN, 4096)
            + records.ENTRY.pack(64, 0, 1)
        )

    def test_winning_shot_rejects_a_loss_but_allows_uct_without_proofs(self):
        raw = bytearray(self.search_game())
        offset = len(raw) - records.ENTRY.size - SEARCH.size
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shots.bin"
            SEARCH.pack_into(raw, 8 + records.HEADER_V2.size, 0, 3, Proof.UNKNOWN, 8)
            SEARCH.pack_into(raw, offset, -1, 6, Proof.LOSS, 4096)
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "terminal"):
                list(records.samples(path))
            SEARCH.pack_into(raw, 8 + records.HEADER_V2.size, 1, 12, Proof.WIN, 8)
            SEARCH.pack_into(raw, offset, 1, 1, Proof.UNKNOWN, 4096)
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "terminal"):
                list(records.samples(path))
            SEARCH.pack_into(raw, 8 + records.HEADER_V2.size, 1, 3, Proof.UNKNOWN, 8)
            path.write_bytes(raw)
            self.assertEqual(list(records.samples(path))[-1][-1].proof, Proof.UNKNOWN)

    def test_move_and_shot_proofs_must_agree(self):
        raw = bytearray(self.search_game())
        SEARCH.pack_into(raw, 8 + records.HEADER_V2.size, -1, 12, Proof.LOSS, 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "conflict.bin"
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "consecutive"):
                records.make_cache(path)

    def test_search_metadata_preserves_the_move_shot_perspective(self):
        us, them = 15, 15 << 60
        walls = (2**64 - 1) ^ (us | them | (1 << 8))
        raw = self.search_game()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bin"
            path.write_bytes(raw)
            move, shot = [row[-1] for row in records.samples(path)]
            self.assertEqual((move.outcome, shot.outcome), (1, 1))
            self.assertEqual((move.budget, shot.budget), (12, 6))
            self.assertEqual(move.visits, (2, 1))
            self.assertEqual(move.policy_counts, (1, 0))
            self.assertEqual(shot.played_action, 4096)
            self.assertEqual(shot.proof, Proof.WIN)
            with np.load(records.make_cache(path)) as data:
                self.assertEqual(data["weights"][0, :2].tolist(), [1, 0])
                self.assertEqual(data["estimates"].tolist(), [1, 1])
            shot_start = (
                8 + records.HEADER_V2.size + SEARCH.size + 2 * records.ENTRY.size
            )
            for cut in (9, 8 + records.HEADER_V2.size + 1, shot_start, len(raw) - 1):
                path.write_bytes(raw[:cut])
                with self.assertRaises(ValueError):
                    list(records.samples(path))
            wrong_side = bytearray(raw)
            records.HEADER_V2.pack_into(
                wrong_side, shot_start, 17, 270, them, walls, 8, 0, 4096, 1
            )
            path.write_bytes(wrong_side)
            with self.assertRaisesRegex(ValueError, "prior action"):
                list(records.samples(path))
            missing = bytearray(
                raw[: shot_start - records.ENTRY.size] + raw[shot_start:]
            )
            records.HEADER_V2.pack_into(missing, 8, 17, us, them, walls, 64, 1, 8, 1)
            path.write_bytes(missing)
            with self.assertRaisesRegex(ValueError, "legal action mask"):
                list(records.samples(path))

    def test_arrival_maps_distinguish_ties_from_separate_rooms(self):
        # First row is a corridor from a1 to g1. Both queens reach the
        # center directly, but kings reach their own halves first.
        planes = np.zeros((2, 8), dtype=np.uint64)
        planes[:, 0] = 1
        planes[:, 1] = 64
        planes[:, 7] = [62, 54]
        planes[:, 5] = records.reach(planes[:, 0], planes[:, 7])
        planes[:, 6] = records.reach(planes[:, 1], planes[:, 7])
        extra = records.territory(planes)
        self.assertEqual(extra[0].tolist(), [2, 32, 0, 0, 6, 48, 0, 0])
        self.assertEqual(extra[1].tolist(), [2, 32, 6, 48, 6, 48, 6, 48])

    def test_future_arrows_rotate_sides_and_stop_at_game_end(self):
        games = np.repeat([1, 1, 1, 1, 2, 2], 2)
        outcome = np.repeat([0, 1, 0, 1, 0, 1], 2)
        planes = np.zeros((12, 8), dtype=np.int64)
        planes[1::2, 3] = 1
        planes[:, 2] = np.repeat([0, 2, 6, 14, 0, -(1 << 63)], 2)
        labels = records.future_arrows(games, planes, outcome)
        self.assertEqual(
            labels[::2].tolist(),
            [[10, 14], [4, 12], [8, 8], [0, 0], [-(1 << 63), -(1 << 63)], [0, 0]],
        )
        np.testing.assert_equal(labels[::2], labels[1::2])
        planes[4:6, 2] = 14
        with self.assertRaises(ValueError):
            records.future_arrows(games, planes, outcome)

    def test_symmetries_preserve_planes_rays_and_arrows(self):
        inverse, mapping = records.symmetry_tables()
        self.assertEqual(len({tuple(r) for r in inverse}), 8)
        for t, squares in enumerate(inverse):
            forward = np.argsort(squares)
            for src in range(64):
                self.assertEqual(mapping[t, 4096 + src, 0], 128 + forward[src])
                for dx, dy in records.DIRECTIONS:
                    for distance in range(1, 8):
                        x, y = src % 8 + distance * dx, src // 8 + distance * dy
                        if not (0 <= x < 8 and 0 <= y < 8):
                            break
                        dst = 8 * y + x
                        a, b, ray = mapping[t, 64 * src + dst]
                        self.assertEqual((squares[a], squares[b - 64]), (src, dst))
                        d, n = divmod(ray // 64 - 3, 7)
                        self.assertEqual((ray % 64, n + 1), (a, distance))
                        u, v = records.DIRECTIONS[d]
                        self.assertEqual(
                            (a % 8 + u * distance, a // 8 + v * distance),
                            ((b - 64) % 8, (b - 64) // 8),
                        )
            self.assertEqual(tuple(mapping[t, records.PAD]), (3840,) * 3)

    def test_reach_stops_at_obstacles_and_edges(self):
        us = np.array([1, 1 << 63], dtype=np.uint64)
        blocked = us | np.array([1 << 2, 1 << 61], dtype=np.uint64)
        a, b = map(int, records.reach(us, ~blocked))
        self.assertEqual(a & 255, 2)
        self.assertEqual(b >> 56, 64)
        self.assertEqual(a.bit_count(), 15)
        self.assertEqual(b.bit_count(), 15)

    def test_shard_retains_game_and_player_across_both_actions(self):
        header = records.HEADER.pack
        entry = records.ENTRY.pack
        raw = (
            b"CPAZ01\0\0"
            + header(17, 15, 15 << 60, 0, 64, 1, 2, 0.0)
            + entry(0, 8, 3)
            + entry(1, 9, 1)
            + header(17, 270, 15 << 60, 0, 8, 1, 1, 0.0)
            + entry(64, 0, 2)
        )
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp) / "game.bin"
            path.write_bytes(raw)
            old = next(records.samples(path))[-1]
            self.assertEqual(old.root_value, 0)
            self.assertIsNone(old.played_action)
            self.assertIsNone(old.visits)
            with np.load(records.make_cache(path)) as data:
                self.assertEqual(data["games"].tolist(), [17, 17])
                self.assertEqual(data["outcome"].tolist(), [1, 1])
                self.assertEqual(data["ids"][1, 0], 4096)
                self.assertEqual(data["planes"][1, 3], 256)
                self.assertEqual(data["planes"][1, 4], -1)
                self.assertEqual(data["weights"][0, :2].tolist(), [0.75, 0.25])
            path.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                list(records.records(path))


@unittest.skipUnless(
    HAS_ARRAYS and importlib.util.find_spec("torch"), "install neural extra"
)
class ModelTests(unittest.TestCase):
    def test_parity_requires_finite_scores_and_the_complete_policy(self):
        from training.parity import parse_prediction

        # Square 1 is the only empty square. Either adjacent queen can move
        # there, but only the designated queen can shoot during the next phase.
        us, them = 29, 15 << 60
        walls = (2**64 - 1) ^ (us | them | 2)
        header = f"{us} {them} {walls}"
        move = f"{header} 64 0.5"
        shot = f"{header} 0 0.5"
        self.assertEqual(parse_prediction(f"{move} 129 1 1 2")[2][0], [129, 1])
        self.assertEqual(parse_prediction(f"{shot} 4097 3")[2][0], [4097])
        for text in [
            f"{move} 1 0",
            f"{move} 1 0 1 0",
            f"{move} 1 0 129",
            f"{move} 1 0 129 nan",
            f"{header} 0 inf 4097 1",
            f"{shot} 1 0",
            f"{shot} -1 0",
            f"{header} 1 0 4097 0",
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_prediction(text)

    def test_distillation_preserves_validation_padding_and_side_to_move(self):
        import torch
        from training.fit import Net, Shards, distill, load_frozen

        # One move and one shot by the same player in each partition.
        def game(i):
            return (
                records.HEADER.pack(i, 15, 15 << 60, 0, 64, 1, 2, 0.0)
                + records.ENTRY.pack(0, 8, 3)
                + records.ENTRY.pack(1, 9, 1)
                + records.HEADER.pack(i, 270, 15 << 60, 0, 8, 1, 1, 0.0)
                + records.ENTRY.pack(64, 0, 2)
            )

        with tempfile.TemporaryDirectory(dir=".") as tmp:
            data_file = Path(tmp) / "game.bin"
            data_file.write_bytes(b"CPAZ01\0\0" + game(1) + game(20))
            data = Shards([data_file], torch.device("cpu"), territory=True)
            checkpoint = Path(tmp) / "teacher.pt"
            model = Net(24, 1, context=True)
            with torch.no_grad():
                model.head.weight.zero_()
                model.head.bias.zero_()
            torch.save(model.state_dict(), checkpoint)
            rng = torch.get_rng_state()
            teacher = load_frozen(checkpoint)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(teacher.training)
            self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
            before = data.batch(data.valid, 0)
            distill(data, teacher, 1, 0.5, 0.5)
            torch.testing.assert_close(data.batch(data.valid, 0), before)
            for transform in range(8):
                _, _, pad, target, outcome, _ = data.batch(data.train, transform)
                self.assertEqual(target[0, :2].tolist(), [0.625, 0.375])
                self.assertEqual(target[1, 0].item(), 1.0)
                self.assertTrue((target[pad] == 0).all())
                self.assertEqual(outcome.tolist(), [0.75, 0.75])
            with self.assertRaises(ValueError):
                distill(data, teacher, 1, 0, 1.1)

    def test_growth_preserves_features_and_allows_new_gradients(self):
        import torch
        from training.fit import Net

        old = Net(16, 2, context=True).eval()
        with torch.no_grad():
            for layer in old.context:
                layer.weight.normal_(0, 0.1)
                layer.bias.normal_(0, 0.1)
        x = torch.rand(4, 8, 8, 8)
        bigger = Net(48, 3, 16, context=True).eval()
        bigger.grow_from(old.state_dict())
        output = bigger(torch.cat((x, x), 1))
        torch.testing.assert_close(output, old(x))
        output.sum().backward()
        self.assertGreater(bigger.head.weight.grad[:, 16:].abs().sum().item(), 0)
        self.assertGreater(bigger.blocks[-1][2][1].bias.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            old.grow_from(bigger.state_dict())
        with self.assertRaises(ValueError):
            Net(16, 2).grow_from(old.state_dict())
        broken = old.state_dict()
        del broken["blocks.0.0.0.weight"]
        with self.assertRaises(RuntimeError):
            bigger.grow_from(broken)

    def test_global_context_is_identity_on_warm_start(self):
        import torch
        from training.fit import Net, export

        old = Net(16, 2).eval()
        x = torch.rand(3, 8, 8, 8)
        for inputs, magic in ((8, b"CPAZNET3"), (16, b"CPAZNET4")):
            new = Net(16, 2, inputs, context=True).eval()
            new.warm_start(old.state_dict())
            features = x if inputs == 8 else torch.cat([x, x], 1)
            torch.testing.assert_close(old(x), new(features))
            new(features).sum().backward()
            self.assertGreater(new.context[0].weight.grad.abs().sum().item(), 0)
            with tempfile.TemporaryDirectory(dir=".") as tmp:
                path = Path(tmp) / "network.bin"
                export(new, path)
                self.assertEqual(path.read_bytes()[:8], magic)
                self.assertEqual(
                    path.stat().st_size,
                    16
                    + 4
                    * ((9 * inputs + 1) * 16 + 4 * 145 * 16 + 17 * 60 + 2 * 33 * 32),
                )
            partial = new.state_dict()
            del partial["context.0.bias"]
            with self.assertRaises(RuntimeError):
                new.warm_start(partial)
        with self.assertRaises(ValueError):
            Net(16, 0, context=True)

    def test_optional_arrow_head_leaves_inference_unchanged(self):
        import torch
        from training.fit import Net, losses, export

        model = Net(16, 1).eval()
        auxiliary = torch.nn.Conv2d(16, 1, 1)
        features = torch.zeros((2, 8, 8, 8))
        future = torch.zeros((2, 64, 2))
        future[1, 0, :] = 1
        batch = (
            features,
            torch.zeros(2, 1, 3, dtype=torch.long),
            torch.zeros(2, 1, dtype=torch.bool),
            torch.ones(2, 1),
            torch.zeros(2),
            future,
        )
        with torch.no_grad():
            baseline = losses(model, batch, False)
            guarded = losses(model, batch, False, auxiliary)
        self.assertIsNone(baseline[-1])
        self.assertEqual(guarded[-1][0].item(), 0.0)
        self.assertGreater(guarded[-1][1].item(), 0.0)
        for before, after in zip(baseline[:-1], guarded[:-1], strict=True):
            torch.testing.assert_close(before, after)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            file = Path(tmp) / "test.bin"
            export(model, file)
            self.assertEqual(file.read_bytes()[:8], b"CPAZNET1")
            self.assertEqual(
                file.stat().st_size, 16 + 4 * (73 * 16 + 2 * 145 * 16 + 17 * 60)
            )
