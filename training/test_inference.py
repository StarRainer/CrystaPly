"""Cross-check the offline loader, input expansion and policy projection."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("numpy", "torch"))
if HAS_TORCH:
    import numpy as np
    import torch
    from games.ataxx.verify import index
    from training import ataxx, records
    from training.fit import Net, export, policy_value
    from training.inference import Inference, load_export


@unittest.skipUnless(HAS_TORCH, "install the neural extra to test inference")
class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "weights.bin"

    def test_fit_reexports_the_shared_network(self):
        from training import fit, model

        for name in ("Net", "conv", "policy_value", "export", "load_frozen"):
            self.assertIs(getattr(fit, name), getattr(model, name))
        # Optimizer state in existing checkpoints follows registration order.
        net = model.Net(16, 1, context=True)
        self.assertEqual(
            tuple(dict(net.named_children())), ("stem", "blocks", "head", "context")
        )

    def test_wide_teacher_uses_the_frozen_model_without_an_export(self):
        for game, planes, side in (("ataxx", 8, 7), ("amazons", 16, 8)):
            torch.manual_seed(59)
            net = Net(128, 1, planes, game=game, context=True)
            net(torch.randn(4, planes, side, side))
            net.eval()
            torch.save(net.state_dict(), self.path)
            data = self.path.read_bytes()
            runner = Inference(data, game, "torch-cpu", 1, checkpoint=True)
            x = torch.randn(2, planes, side, side)
            with torch.inference_mode():
                torch.testing.assert_close(
                    runner.model(x), net(x), atol=2e-6, rtol=1e-5
                )
            other = "amazons" if game == "ataxx" else "ataxx"
            with self.assertRaisesRegex(ValueError, "another game"):
                Inference(data, other, "torch-cpu", 1, checkpoint=True)
            with torch.no_grad():
                net.head.bias[0] = torch.nan
            torch.save(net.state_dict(), self.path)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                Inference(self.path.read_bytes(), game, "torch-cpu", 1, checkpoint=True)

    def test_all_formats_with_tail_and_padding(self):
        for game, inputs in (("ataxx", 8), ("amazons", 8), ("amazons", 16)):
            layout = ataxx if game == "ataxx" else records
            ids = [1, index(0, 2), 7] if game == "ataxx" else [1, 64, 4096]
            side = 7 if game == "ataxx" else 8
            for context in (False, True):
                with self.subTest(game=game, inputs=inputs, context=context):
                    torch.manual_seed(55)
                    model = Net(16, 1, inputs, context=context, game=game)
                    if context:
                        torch.nn.init.uniform_(model.context[0].weight, -0.1, 0.1)
                    model.train()
                    model(torch.randn(5, inputs, side, side))
                    state = torch.get_rng_state()
                    before = {k: v.clone() for k, v in model.state_dict().items()}
                    export(model, self.path)
                    self.assertTrue(all(m.training for m in model.modules()))
                    torch.testing.assert_close(
                        model.state_dict(), before, rtol=0, atol=0
                    )
                    model.eval()
                    runner = Inference(
                        self.path.read_bytes(), game, "torch-cpu", 4, fixed=True
                    )
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))
                    rng = np.random.default_rng(75)
                    masks = rng.integers(0, 2**64, (4, inputs), dtype=np.uint64)
                    masks[0, 0] = 1 << 63
                    indices = np.array([ids, ids[::-1], ids, ids], dtype=np.uint16)
                    indices[2, -1] = layout.PAD
                    x = (
                        (masks[..., None] >> np.arange(side * side, dtype=np.uint64))
                        & 1
                    ).astype(np.float32)
                    x = torch.from_numpy(x.reshape(4, inputs, side, side))
                    expected = model(x)
                    projected = layout.symmetry_tables()[1][0][indices]
                    logits, values = policy_value(
                        expected,
                        torch.from_numpy(projected),
                        torch.from_numpy(indices == layout.PAD),
                    )
                    wanted = (
                        torch.cat(((values / 2).tanh()[:, None], logits), 1)
                        .detach()
                        .numpy()
                    )
                    for s in (slice(None), slice(1, 2), slice(3, None, -1)):
                        got, echo = runner.predict(masks[s], indices[s])
                        np.testing.assert_array_equal(echo, indices[s])
                        np.testing.assert_allclose(got, wanted[s], atol=2e-6)
                    self.assertEqual(runner.report()["padding"], 3)

    def test_two_slots_reverse_completion_and_reuse(self):
        from training.leaf_trace import load_trace
        from training.test_leaf_trace import write_sample
        from training.wire import Batch, Layout

        for game in ("ataxx", "amazons"):
            path = self.path.with_name(game)
            model = write_sample(path, game)
            _, requests = load_trace(path, model)
            layout = Layout.inspect(model, game)
            batches = [
                Batch.parse(item.frame, layout, i, 2)
                for i, item in enumerate(requests, 1)
            ]
            runner = Inference(model, game, "torch-cpu", 2)
            runner.prewarm([1, 2], 2)
            runner.submit(batches[0], 0)
            with self.assertRaisesRegex(ValueError, "Unavailable"):
                runner.submit(batches[1], 0)
            with self.assertRaisesRegex(ValueError, "configuration"):
                runner.prewarm([1], 1)
            runner.submit(batches[1], 1)
            requests[1].check(runner.finish(1))
            with self.assertRaisesRegex(ValueError, "pending"):
                runner.finish(1)
            requests[0].check(runner.finish(0))
            requests[2].check(runner.evaluate(batches[2]))
            self.assertEqual(runner.report()["rows"], 4)
            self.assertEqual(runner.report()["padding"], 2)

    def test_reject_invalid_jump_duplicate_and_misplaced_padding(self):
        export(Net(16, 1, 8, game="ataxx"), self.path)
        runner = Inference(self.path.read_bytes(), "ataxx", "torch-cpu", 1)
        for actions in ([49, 1], [1, 1], [ataxx.PAD, 1], [1, ataxx.PAD, 7]):
            with self.assertRaisesRegex(ValueError, "projection"):
                runner.predict(
                    np.zeros((1, 8), dtype=np.uint64),
                    np.array([actions], dtype=np.uint16),
                )

    def test_single_wire_row_checks_ids_and_identity_before_submission(self):
        from training.test_wire import weights, zeros
        from training.wire import BATCH, ROW, Batch, Layout

        for game in ("ataxx", "amazons"):
            data = weights(game)
            runner = Inference(data, game, "torch-cpu", 1)
            layout = Layout.inspect(data, game)

            def single(ids, *, count=None, row=0):
                n = len(ids)
                frame = BATCH.pack(1, 1, n)
                frame += ROW.pack(2**63 + 7, 3, n if count is None else count, row)
                frame += struct.pack(f"<{n}H", *ids) + bytes(layout.planes * 8)
                return Batch.parse(frame, layout, 1, 1)

            high = int(np.flatnonzero(runner.valid_id[:-1])[-1])
            invalid = int(np.flatnonzero(~runner.valid_id)[0])
            for bad in (
                single([1, 1]),
                single([invalid]),
                single([65535]),
                single([1, layout.pad]),
                single([1], row=1),
                single([1], count=0),
                single([1, high], count=1),
            ):
                with self.assertRaises(ValueError):
                    runner.evaluate(bad)
                self.assertFalse(runner.pending)
            a, b = single([1, high]), single([7])
            received = runner.evaluate(a)
            self.assertEqual(runner.evaluate(b), zeros(b))
            self.assertEqual(received, zeros(a))
            self.assertEqual(runner.report()["rows"], 2)

    def test_projection_marks_are_row_local_and_reset_on_reuse(self):
        from training.test_wire import weights

        for game in ("ataxx", "amazons"):
            runner = Inference(weights(game), game, "torch-cpu", 3)
            high = int(np.flatnonzero(runner.valid_id[:-1])[-1])
            ids = np.array(
                [[1, high, 7, 2], [high, 1, runner.pad, runner.pad], [1, 7, 2, high]],
                dtype=np.uint16,
            )
            masks = np.zeros((3, 8), dtype=np.uint64)
            for i in range(3):
                bad = ids.copy()
                bad[i, 1] = bad[i, 0]
                with self.assertRaisesRegex(ValueError, "projection"):
                    runner.predict(masks, bad)
                _, actual = runner.predict(masks[: i + 1], ids[: i + 1])
                np.testing.assert_array_equal(actual, ids[: i + 1])

    def test_reject_malformed_weights_and_masks(self):
        export(Net(16, 1, 8), self.path)
        data = self.path.read_bytes()
        for invalid in (
            data[:-1],
            data + b"x",
            data[:-4] + struct.pack("<f", float("inf")),
        ):
            with self.assertRaises(ValueError):
                load_export(invalid, "amazons")
        with self.assertRaises(ValueError):
            load_export(data, "ataxx")
        runner = Inference(data, "amazons", "torch-cpu", 2)
        with self.assertRaises(ValueError):
            runner.predict(
                np.zeros((2, 8), dtype=np.uint64),
                np.full((2, 1), 65535, dtype=np.uint16),
            )
