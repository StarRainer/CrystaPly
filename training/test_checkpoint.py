"""Exercise pause and recovery through the training CLI on both games."""

from contextlib import redirect_stderr, redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
    "install the neural extra",
)
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inputs(self, game):
        from training.test_ataxx import game as ataxx
        from training.test_neural import RecordTests
        from training import records
        from training.targets import SEARCH

        def amazons(i):
            raw = bytearray(RecordTests.search_game()[8:])
            shot = records.HEADER.size + SEARCH.size + 2 * records.ENTRY.size
            for offset in (0, shot):
                raw[offset : offset + 8] = i.to_bytes(8, "little")
            return raw

        path = self.root / (game + ".bin")
        magic, build = (
            (b"CPAX02\0\0", ataxx) if game == "ataxx" else (b"CPAZ02\0\0", amazons)
        )
        path.write_bytes(magic + b"".join(build(i) for i in range(5)))
        cmd = [
            str(path),
            "--game",
            game,
            "--device",
            "cpu",
            "--epochs",
            "3",
            "--batch",
            "3",
            "--blocks",
            "1",
            "--context",
            "--checkpoint-every",
            "2",
        ]
        if game == "amazons":
            cmd.extend(["--arrow-weight", "0.1", "--territory"])
        return cmd

    def fit(self, cmd, out, *, resume=False, pause_at=None):
        from training import fit

        argv = [*cmd, "--output", str(out)]
        if resume:
            argv.append("--continue-run")
        with redirect_stdout(io.StringIO()):
            if pause_at is None:
                fit.main(argv)
            else:
                losses = fit.losses
                seen = 0

                def request(model, *args):
                    nonlocal seen
                    if model.training:
                        seen += 1
                        if seen == pause_at:
                            (out / "PAUSE").touch()
                    return losses(model, *args)

                with patch.object(fit, "losses", request):
                    fit.main(argv)

    def snapshot(self, out):
        import torch

        return torch.load(out / "last.pt", weights_only=True, map_location="cpu")

    def assert_same(self, left, right):
        import torch

        if isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for k in left:
                self.assert_same(left[k], right[k])
        elif isinstance(left, (tuple, list)):
            for x, y in zip(left, right, strict=True):
                self.assert_same(x, y)
        elif isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        else:
            self.assertEqual(left, right)

    def test_continuation_matches_continuous_training(self):
        for game in ("ataxx", "amazons"):
            with self.subTest(game=game):
                cmd = self.inputs(game)
                full, split = self.root / (game + "-full"), self.root / game
                self.fit(cmd, full)
                expected = self.snapshot(full)
                batches = expected["parts"]["scheduler"]["total_steps"] // 3
                self.fit(cmd, split, pause_at=batches + 1)
                paused = self.snapshot(split)
                self.assertEqual((len(paused["history"]), paused["batch"]), (1, 1))
                self.assertEqual(
                    paused["parts"]["scheduler"]["last_epoch"], batches + 1
                )
                self.assertEqual(len(paused["order"]), paused["settings"]["train"])
                with self.assertRaisesRegex(ValueError, "PAUSE"):
                    self.fit(cmd, split, resume=True)
                (split / "PAUSE").unlink()
                # Stop again on the last batch, immediately before validation.
                self.fit(cmd, split, resume=True, pause_at=batches - 1)
                self.assertEqual(self.snapshot(split)["batch"], batches)
                (split / "PAUSE").unlink()
                (split / "metrics.jsonl").write_text("incomplete")
                (split / "best.bin").unlink()
                self.fit(cmd, split, resume=True)
                actual = self.snapshot(split)
                for key in ("parts", "best", "torch_rng", "rng", "order", "batch"):
                    self.assert_same(actual[key], expected[key])
                self.assertEqual(
                    (split / "best.bin").read_bytes(), (full / "best.bin").read_bytes()
                )
                metrics = [
                    json.loads(s)
                    for s in (split / "metrics.jsonl").read_text().splitlines()
                ]
                self.assertEqual(metrics, actual["history"])
                for x, y in zip(metrics, expected["history"], strict=True):
                    x.pop("seconds")
                    y.pop("seconds")
                    self.assertEqual(x, y)

    def test_reject_changed_config_and_examples(self):
        from training import ataxx
        import numpy as np

        cmd = self.inputs("ataxx")
        out = self.root / "partial"
        self.fit(cmd, out, pause_at=1)
        (out / "PAUSE").unlink()
        saved = (out / "last.pt").read_bytes()
        with self.assertRaisesRegex(ValueError, "settings or inputs"):
            self.fit([*cmd, "--seed", "17"], out, resume=True)
        cache = ataxx.make_cache(Path(cmd[0]))
        with np.load(cache) as shard:
            arrays = dict(shard)
        arrays["outcome"][0] = 1 - arrays["outcome"][0]
        np.savez(cache, **arrays)
        with self.assertRaisesRegex(ValueError, "settings or inputs"):
            self.fit(cmd, out, resume=True)
        self.assertEqual(saved, (out / "last.pt").read_bytes())

    def test_bad_checkpoint_never_repairs_outputs(self):
        import torch

        cmd = self.inputs("amazons") + ["--reply-weight", "0.25"]
        out = self.root / "paused"
        self.fit(cmd, out, pause_at=4)
        (out / "PAUSE").unlink()
        original = self.snapshot(out)
        self.assertEqual((len(original["history"]), original["batch"]), (1, 1))
        files = [out / name for name in ("metrics.jsonl", "best.pt", "best.bin")]
        for path in files:
            path.write_bytes(b"preserve me")

        for label, corrupt in {
            "held out": lambda s: s["order"].index_fill_(0, torch.tensor([0]), 0),
            "duplicate": lambda s: s["order"].fill_(s["order"][0].item()),
            "out of range": lambda s: s["order"].add_(1),
            "wrong type": lambda s: s.update(order=s["order"].float()),
            "missing order": lambda s: s.update(order=None),
            "boolean batch": lambda s: s.update(batch=True),
            "elapsed": lambda s: s.update(seconds=float("nan")),
            "epoch": lambda s: s["history"][0].update(epoch=2),
            "best score": lambda s: s["history"][0].update(best=0),
            "no best": lambda s: s.update(best=None),
            "broken best": lambda s: s["best"].pop("head.bias"),
            "nan best": lambda s: s["best"]["head.bias"].fill_(float("nan")),
            "nan model": lambda s: s["parts"]["model"]["head.bias"].fill_(float("nan")),
            "infinite moment": lambda s: s["parts"]["optimizer"]["state"][0][
                "exp_avg"
            ].fill_(float("inf")),
            "missing head": lambda s: s["parts"].pop("reply_head"),
            "schedule": lambda s: s["parts"]["scheduler"].update(total_steps=99),
            "step": lambda s: s["parts"]["scheduler"].update(last_epoch=0),
            "optimizer groups": lambda s: s["parts"]["optimizer"].pop("param_groups"),
            "missing moments": lambda s: s["parts"]["optimizer"]["state"].clear(),
            "optimizer step": lambda s: s["parts"]["optimizer"]["state"][0][
                "step"
            ].zero_(),
            "python rng": lambda s: s.update(rng=None),
            "torch rng": lambda s: s.update(torch_rng=s["torch_rng"][:1]),
        }.items():
            with self.subTest(label):
                state = copy.deepcopy(original)
                corrupt(state)
                torch.save(state, out / "last.pt")
                with self.assertRaises(ValueError):
                    self.fit(cmd, out, resume=True)
                for path in files:
                    self.assertEqual(path.read_bytes(), b"preserve me")

    def test_resume_before_first_update_and_after_last_epoch(self):
        from training import fit

        cmd = self.inputs("ataxx")
        out = self.root / "interrupted"
        with patch.object(fit, "losses", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.fit(cmd, out)
        self.assertEqual(self.snapshot(out)["parts"]["optimizer"]["state"], {})
        self.fit(cmd, out, resume=True)
        expected = (out / "best.bin").read_bytes()
        (out / "best.bin").unlink()
        with patch.object(fit, "losses", side_effect=AssertionError):
            self.fit(cmd, out, resume=True)
        self.assertEqual(expected, (out / "best.bin").read_bytes())

    def test_preparation_detects_input_replacement(self):
        from training import fit

        cmd = self.inputs("ataxx")
        source = self.root / "source"
        self.fit(cmd, source)
        weights = source / "best.pt"
        shard = Path(cmd[0])
        for option, path, owner, method in (
            (
                ["--teacher", str(weights), "--teacher-policy", "0.5"],
                weights,
                fit,
                "distill",
            ),
            (["--resume", str(weights)], weights, fit.Net, "warm_start"),
            ([], shard, fit, "Shards"),
        ):
            with self.subTest(method):
                before = path.read_bytes()
                original = getattr(owner, method)

                def replace(*args, **kwargs):
                    result = original(*args, **kwargs)
                    path.write_bytes(b"replaced")
                    return result

                out = self.root / method
                with patch.object(owner, method, replace):
                    with self.assertRaisesRegex(ValueError, "inputs changed"):
                        self.fit(cmd + option, out)
                self.assertFalse(out.exists())
                path.write_bytes(before)

    def test_continue_verifies_but_does_not_reload_initial_weights(self):
        from training.fit import Net

        cmd = self.inputs("ataxx")
        source, out = self.root / "source", self.root / "paused"
        self.fit(cmd, source)
        weights = source / "best.pt"
        cmd += ["--resume", str(weights)]
        self.fit(cmd, out, pause_at=1)
        (out / "PAUSE").unlink()
        with patch.object(Net, "warm_start", side_effect=AssertionError):
            self.fit(cmd, out, resume=True)
            weights.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "settings or inputs"):
                self.fit(cmd, out, resume=True)

    def test_nonfinite_hyperparameters_fail_before_training(self):
        cmd = self.inputs("amazons")
        for option in ("--lr", "--value-weight", "--arrow-weight", "--reply-weight"):
            with self.subTest(option), redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    self.fit([*cmd, option, "inf"], self.root / "bad")
                self.assertIn("finite", errors.getvalue())

    def test_invalid_run_fails_before_reading_training_inputs(self):
        cmd = ["missing.bin", "--device", "cpu"]
        with self.assertRaises(FileExistsError):
            self.fit(
                cmd + ["--teacher", "missing.pt", "--teacher-value", "1"], self.root
            )
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.fit(cmd + ["--context", "--blocks", "0"], self.root / "new")
        self.assertIn("--context", errors.getvalue())

    def test_reply_head_is_recoverable_and_absent_from_export(self):
        import torch

        for game in ("ataxx", "amazons"):
            cmd = self.inputs(game) + ["--reply-weight", "0.25"]
            full, split = self.root / f"{game}-full", self.root / game
            self.fit(cmd, full)
            self.fit(cmd, split, pause_at=2)
            (split / "PAUSE").unlink()
            self.fit(cmd, split, resume=True)
            expected, actual = self.snapshot(full), self.snapshot(split)
            self.assertIn("reply_head", actual["parts"])
            self.assert_same(actual["parts"], expected["parts"])
            self.assertEqual(
                (split / "best.bin").read_bytes(), (full / "best.bin").read_bytes()
            )
            weights = torch.load(
                split / "best.pt", weights_only=True, map_location="cpu"
            )
            self.assertFalse(any("reply" in k for k in weights))

    def test_wide_teachers_resume_and_distill_into_deployable_students(self):
        import torch
        from training.export import export_native
        from training.fit import export, load_frozen
        from training.inference import load_checkpoint, load_export
        from training.model_format import inspect_model

        for game in ("ataxx", "amazons"):
            cmd = self.inputs(game)
            source = self.root / f"{game}-source"
            self.fit(cmd, source)
            wide = [
                *cmd,
                "--width",
                "128",
                "--teacher-only",
                "--grow",
                "--resume",
                str(source / "best.pt"),
                "--reply-weight",
                "0.25",
            ]
            full = self.root / f"{game}-wide"
            split = self.root / f"{game}-paused"
            self.fit(wide, full)
            self.fit(wide, split, pause_at=2)
            (split / "PAUSE").unlink()
            self.fit(wide, split, resume=True)
            self.assert_same(
                self.snapshot(full)["parts"], self.snapshot(split)["parts"]
            )
            self.assertFalse((full / "best.bin").exists())
            self.assertFalse((split / "best.bin").exists())
            teacher = load_frozen(split / "best.pt")
            self.assertEqual(teacher.head.in_channels, 128)
            with self.assertRaisesRegex(ValueError, "PyTorch teachers"):
                export(teacher, split / "bad.bin")
            self.assertFalse((split / "bad.bin").exists())
            native = split / "local.bin"
            export_native(split / "best.pt", native)
            data = native.read_bytes()
            self.assertEqual(inspect_model(data, game, local=True)[1], 128)
            with self.assertRaises(ValueError):
                inspect_model(data, game)
            with self.assertRaises(FileExistsError):
                export_native(split / "best.pt", native)
            with self.assertRaisesRegex(ValueError, "best.pt"):
                export_native(split / "last.pt", split / "invalid.bin")
            self.assertFalse((split / "invalid.bin").exists())
            network = load_export(data, game)
            folded = load_checkpoint((split / "best.pt").read_bytes(), game)
            self.assert_same(network.state_dict(), folded.state_dict())
            side = 7 if game == "ataxx" else 8
            x = torch.randint(2, (2, network.stem.in_channels, side, side)).float()
            # Folding changes FP32 accumulation order in the unfused comparison.
            torch.testing.assert_close(network(x), teacher(x), atol=2e-5, rtol=1e-5)
            student = self.root / f"{game}-student"
            self.fit(
                [
                    *cmd,
                    "--teacher",
                    str(split / "best.pt"),
                    "--teacher-policy",
                    "0.5",
                    "--teacher-value",
                    "0.5",
                ],
                student,
            )
            self.assertEqual(
                inspect_model((student / "best.bin").read_bytes(), game)[1], 16
            )
            result = torch.load(student / "best.pt", weights_only=True)
            self.assertTrue(all(torch.isfinite(x).all() for x in result.values()))

    def test_wide_network_needs_explicit_teacher_mode(self):
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            self.fit(self.inputs("ataxx") + ["--width", "128"], self.root / "wide")
        self.assertIn("--teacher-only", errors.getvalue())
        self.assertFalse((self.root / "wide").exists())

    def test_failed_save_preserves_latest_committed_step(self):
        from training import checkpoint

        cmd = self.inputs("ataxx")
        out = self.root / "broken"
        self.fit(cmd, out, pause_at=1)
        (out / "PAUSE").unlink()
        with patch.object(checkpoint.torch, "save", side_effect=OSError("full disk")):
            with self.assertRaisesRegex(OSError, "full disk"):
                self.fit(cmd, out, resume=True)
        self.assertEqual(self.snapshot(out)["batch"], 1)
        self.fit(cmd, out, resume=True)
        self.assertEqual(len(self.snapshot(out)["history"]), 3)
