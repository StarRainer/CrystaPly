"""End-to-end checks of exploration, label selection and reply targets."""

import importlib.util
import unittest

from training import generate
from training.test_generate import GenerationCase


class ExplorationTests(GenerationCase):
    def test_exploration_replays_across_backends_and_cache_modes(self):
        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.sharpen = None
            args.visits = 8
            original = generate.generate(args)
            args.directory = self.root / f"{game}-identity"
            args.root_noise = [0, 10]
            args.temperature = ["4", "1", "1"]
            self.assertEqual(
                generate.generate(args)["dataset_id"], original["dataset_id"]
            )
            args.root_noise = [0.5, 10]
            args.temperature = ["10", "1.25", "0.5"]
            args.directory = self.root / f"{game}-noise"
            noisy = generate.generate(args)
            self.assertNotEqual(noisy["dataset_id"], original["dataset_id"])
            self.assertEqual(noisy["temperature"], [10, 1.25, 0.5])
            self.assertEqual(noisy["root_noise"], [0.5, 10])
            with self.assertRaisesRegex(ValueError, "sampling schedule"):
                generate.inspect_games(
                    args.directory / "selfplay.bin", noisy | {"temperature": [0, 0, 0]}
                )
            batch = self.options(game, "batch-cpu")
            batch.visits, batch.sharpen = args.visits, None
            batch.root_noise, batch.temperature = args.root_noise, args.temperature
            self.assertEqual(
                generate.generate(batch)["dataset_id"], noisy["dataset_id"]
            )
            args.workers, args.eval_cache = 1, 128
            args.directory = self.root / f"{game}-cached"
            self.assertEqual(generate.generate(args)["dataset_id"], noisy["dataset_id"])
            args.temperature = ["8", "1", "0"]
            args.reuse_tree = True
            args.directory = self.root / f"{game}-promoted"
            reused = generate.generate(args)
            self.assertGreater(reused["report"]["hits"], 0)
            args.workers, args.eval_cache = 2, 0
            args.directory = self.root / f"{game}-uncached"
            self.assertEqual(
                generate.generate(args)["dataset_id"], reused["dataset_id"]
            )

    def test_diversity_counts_exact_sequences_and_both_amazons_phases(self):
        from training.diversity import summarize

        for game in ("ataxx", "amazons"):
            args = self.options(game)
            generate.generate(args)
            once = summarize(game, [args.directory], 4)
            twice = summarize(game, [args.directory] * 2, 4)
            self.assertEqual(once["games"], args.games)
            self.assertEqual(twice["distinct_ids"], args.games)
            self.assertEqual(twice["distinct_games"], once["distinct_games"])
            self.assertEqual(twice["distinct_prefixes"], once["distinct_prefixes"])
            self.assertEqual(
                twice["repeated_games"], once["repeated_games"] + args.games
            )
            self.assertEqual("shot" in once["phases"], game == "amazons")
            self.assertGreater(once["phases"]["move"]["visited"], 0)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
        "install the neural extra",
    )
    def test_full_budget_filter_preserves_history_and_split(self):
        import torch
        from training.annotations import decisions
        from training.fit import Shards

        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.deepen = [401, 2, 3]
            args.root_noise = [0.25, 10]
            generate.generate(args)
            path = args.directory / "selfplay.bin"
            options = dict(game=game, arrows=game == "amazons")
            all_rows = Shards([path], "cpu", **options)
            full = Shards([path], "cpu", full_search_only=True, **options)
            expected = [
                (r.game, r.target.budget == (1 if r.phase else 3) * 3)
                for r in decisions(path, game)
                if r.target
            ]
            mask = torch.tensor([keep for _, keep in expected])
            self.assertGreater(len(mask), mask.sum().item())
            self.assertEqual(
                len(full.valid), sum(gid % 20 == 0 and keep for gid, keep in expected)
            )
            for key, values in all_rows.data.items():
                self.assertTrue(torch.equal(values[mask], full.data[key]))

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
        "install the neural extra",
    )
    def test_reply_policy_stays_within_the_game_and_transforms_with_the_input(self):
        import torch
        from training.fit import Shards, Net, losses
        from training.annotations import decisions

        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.forced_playouts = 2
            paths = []
            for start in (18, 38):
                args.directory = self.root / f"{game}-{start}"
                args.start = start
                generate.generate(args)
                paths.append(args.directory / "selfplay.bin")
            for filtered in (False, True):
                data = Shards(
                    paths, "cpu", game=game, replies=True, full_search_only=filtered
                )
                rows = [
                    r
                    for path in paths
                    for r in decisions(path, game)
                    if r.target
                    and (not filtered or r.target.budget > (1 if r.phase else 3))
                ]
                indices = {(r.game, r.index): i for i, r in enumerate(rows)}
                expected = [
                    indices.get(
                        (r.game, r.index + (2 - r.phase if game == "amazons" else 1)),
                        -1,
                    )
                    for r in rows
                ]
                self.assertEqual(data.data["reply"].tolist(), expected)
                ok = next(i for i in data.train.tolist() if expected[i] >= 0)
                end = next(i for i in data.train.tolist() if expected[i] < 0)
                sample = torch.tensor([ok, end])
                for t in range(8):
                    ids, pad, values, valid = data.reply_batch(sample, t)
                    self.assertEqual(valid.tolist(), [True, False])
                    actual = data.action_batch(torch.tensor([expected[ok]]), t)
                    for value, reference in zip(
                        (ids, pad, values), actual, strict=True
                    ):
                        torch.testing.assert_close(value[:1], reference)
                model = Net(16, 1, game=game)
                head = torch.nn.Conv2d(16, model.head.out_channels - 1, 1)
                loss = losses(
                    model,
                    data.batch(sample, 7),
                    False,
                    None,
                    head,
                    data.reply_batch(sample, 7),
                )[-2]
                self.assertGreaterEqual(loss[0].item(), 0)
                self.assertEqual(loss[1].item(), 0)
                loss.sum().backward()
                self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_extended_targets_are_separate_from_search_evidence(self):
        from training.annotations import decisions
        from training.targets import Proof

        for game in ("ataxx", "amazons"):
            for method in ("forced", "gumbel"):
                ids = set()
                for backend in ("cpu", "batch-cpu"):
                    args = self.options(game, backend)
                    args.directory = self.root / f"{game}-{method}-{backend}"
                    args.visits = 12
                    if method == "gumbel":
                        args.gumbel, args.sharpen = 7, None
                    else:
                        args.root_noise, args.forced_playouts = [0.25, 10], 2
                    info = generate.generate(args)
                    self.assertEqual(info["format"], 3)
                    ids.add(info["dataset_id"])
                    path = args.directory / "selfplay.bin"
                    packed = decisions(path, game, compact=True)
                    changed = 0
                    for row, compact in zip(decisions(path, game), packed, strict=True):
                        t = row.target
                        self.assertEqual(t, compact.original())
                        if not t or t.proof != Proof.UNKNOWN:
                            continue
                        self.assertEqual(sum(t.visits), t.budget)
                        changed += t.visits != t.policy_counts
                        if method == "gumbel":
                            self.assertEqual(t.played_action, t.best_action)
                            self.assertLessEqual(
                                abs(sum(t.policy_counts) - 2**24), len(t.actions)
                            )
                        else:
                            self.assertTrue(
                                all(
                                    p <= n
                                    for p, n in zip(
                                        t.policy_counts, t.visits, strict=True
                                    )
                                )
                            )
                    self.assertGreater(changed, 0)
                self.assertEqual(len(ids), 1)

    def test_extended_shards_reject_missing_or_empty_labels(self):
        from training.annotations import decisions
        from training import ataxx, records
        from training.targets import SEARCH

        for game in ("ataxx", "amazons"):
            args = self.options(game)
            args.start, args.games = 0, 1
            args.sharpen, args.gumbel = None, 8
            generate.generate(args)
            path = args.directory / "selfplay.bin"
            target = next(decisions(path, game)).target
            offset = (
                8
                + SEARCH.size
                + (
                    records.HEADER.size
                    if game == "amazons"
                    else ataxx.GAME.size + ataxx.TURN.size
                )
            )
            raw = bytearray(path.read_bytes())
            path.write_bytes(raw[: offset + 1])
            with self.assertRaisesRegex(ValueError, "Truncated policy"):
                list(decisions(path, game))
            raw[offset : offset + 4 * target.action_count] = bytes(
                4 * target.action_count
            )
            path.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "policy target"):
                list(decisions(path, game))

    def test_reject_invalid_exploration_settings(self):
        for incompatible in (
            "sharpen",
            "root_noise",
            "reuse_tree",
            "forced_playouts",
            "temperature",
        ):
            args = self.options()
            args.gumbel, args.sharpen = 4, None
            setattr(
                args,
                incompatible,
                {"root_noise": [0.25, 10], "sharpen": [3, 2]}.get(incompatible, True),
            )
            with self.assertRaisesRegex(ValueError, "Gumbel"):
                generate.generate(args)
        for noise in ([1.1, 1], [-0.1, 1], [0.5, 0], [0.5, float("nan")]):
            args = self.options()
            args.root_noise = noise
            with self.assertRaisesRegex(ValueError, "Root noise"):
                generate.generate(args)
        for values in (
            ["3", "-1", "1"],
            ["3", "1", "inf"],
            ["-1", "1", "0"],
            ["4", "1", "0"],
        ):
            args = self.options()
            args.temperature = values
            if values[0] != "4":
                args.sharpen = None
            with self.assertRaisesRegex(ValueError, "temperature"):
                generate.generate(args)
