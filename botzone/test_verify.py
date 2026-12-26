"""Exercise the offline handoff with synthetic builds and saved JSON receipts."""

import json
import struct
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from botzone import package, verify

ACCOUNT = "a" * 24


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "build with spaces"
        self.descriptor = self.out / "build.json"
        self.source = self.out / "submission.rs"

    def build(self, *, storage=True, persistent=True):
        args = Namespace(
            game="Ataxx",
            out=self.out,
            persistent=persistent,
            model=None,
            runtime=None,
            data_version=None,
        )
        if storage:
            args.model = self.root / "model.bin"
            args.model.write_bytes(
                struct.pack("<8sII", b"CPAXNET1", 16, 0)
                + bytes(4 * (73 * 16 + 17 * 18))
            )
            args.runtime = self.root / "runtime.json"
            args.runtime.write_text(
                json.dumps(dict(zip(package.PARAMS, (1, 0, 5)))), encoding="utf8"
            )
            args.data_version = "trial"
        result = "compiled+persistent" if persistent else "compiled+opening"
        with (
            patch.object(package, "compile_source", return_value=result),
            patch.object(package, "git_info", return_value={}),
        ):
            return package.build(args)

    def write_report(self, report):
        self.descriptor.write_text(json.dumps(report), encoding="utf8")

    def receipts(self, report):
        paths = []
        for item in report["storage"]:
            path = self.root / (Path(item["path"]).name + ".json")
            row = dict(
                action="upload",
                author_id=ACCOUNT,
                remote=item["path"].removeprefix("data/"),
                bytes=item["bytes"],
                sha256=item["sha256"],
                dry_run=False,
                verified=True,
            )
            path.write_text(json.dumps(row), encoding="utf8")
            paths.append(path)
        return paths

    def test_single_run_without_storage_or_skill(self):
        self.build(storage=False, persistent=False)
        with patch.object(subprocess, "run", side_effect=AssertionError):
            result = verify.verify(self.out)
        self.assertEqual(result["storage_status"], "not_required")
        self.assertFalse(result["persistent"])
        self.assertEqual(result["storage"], [])
        with self.assertRaises(ValueError):
            verify.verify(self.out, ACCOUNT)

    def test_legacy_build_without_tree_reuse(self):
        report = self.build()
        del report["reuse_tree"]
        source = self.source.read_bytes()
        # Mimic the old source with no configurable tree reuse.
        source = source.replace(package.reuse_binding(False), b"false")
        self.source.write_bytes(source)
        self.write_report(
            dict(report, sha256=package.digest(source), bytes=len(source))
        )
        self.assertFalse(verify.verify(self.out)["reuse_tree"])

    def test_cli_lists_upload_paths_and_matches_unordered_receipts(self):
        report = self.build()
        model, cfg = self.receipts(report)
        uploaded = json.loads(model.read_text(encoding="utf8"))
        model.write_text(json.dumps(dict(uploaded, reused=True)), encoding="utf8")
        row = json.loads(cfg.read_text(encoding="utf8"))
        row["action"] = "verify"
        del row["dry_run"]
        cfg.write_text(json.dumps(row), encoding="utf-8-sig")
        cmd = [sys.executable, "-S", "-m", "botzone.verify", self.out]
        plan = json.loads(subprocess.check_output(cmd))
        self.assertEqual(plan["storage_status"], "not_checked")
        self.assertEqual(plan["source"], str(self.source))
        self.assertEqual(plan["sha256"], report["sha256"])
        self.assertEqual(
            (plan["game"], plan["language"], plan["protocol"]),
            ("Ataxx", "rs", "simple"),
        )
        self.assertTrue(plan["persistent"])
        self.assertEqual(
            [item["remote"] for item in plan["storage"]],
            ["ataxx/trial/model.bin", "ataxx/trial/search.cfg"],
        )
        for item in plan["storage"]:
            self.assertEqual(Path(item["local"]), self.out / "data" / item["remote"])
        args = ["--account", ACCOUNT, "--receipt", cfg, "--receipt", model]
        checked = json.loads(subprocess.check_output(cmd + args))
        self.assertEqual(checked, dict(plan, storage_status="receipts_matched"))
        model.unlink()
        failed = subprocess.run(cmd + args, capture_output=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(failed.stdout)
        self.assertNotIn(b"Traceback", failed.stderr)

    def test_reject_partial_duplicate_and_mismatched_receipts(self):
        model, cfg = self.receipts(self.build())
        for account, paths in [
            (None, [model, cfg]),
            (ACCOUNT, []),
            (ACCOUNT, [model]),
            (ACCOUNT, [model, model]),
            (ACCOUNT, [model, cfg, cfg]),
            ("b" * 24, [model, cfg]),
        ]:
            with (
                self.subTest(account=account, paths=paths),
                self.assertRaises(ValueError),
            ):
                verify.verify(self.out, account, paths)
        original = json.loads(model.read_text(encoding="utf8"))
        missing_flag = original.copy()
        del missing_flag["dry_run"]
        for bad in [
            missing_flag,
            dict(original, dry_run=True, reused=True),
            dict(original, author_id="b" * 24),
            dict(original, verified=False),
            dict(original, verified=1),
            dict(original, action="download"),
            dict(original, remote="data/ataxx/trial/model.bin"),
            dict(original, sha256="0" * 64),
            dict(original, bytes=1),
        ]:
            model.write_text(json.dumps(bad), encoding="utf8")
            with self.subTest(receipt=bad), self.assertRaises(ValueError):
                verify.verify(self.out, ACCOUNT, [model, cfg])

    def test_reject_wrong_descriptor_and_source(self):
        report = self.build(storage=False)
        for change in [
            dict(checked=False),
            dict(game="Amazons"),
            dict(artifact="../submission.rs"),
            dict(language="cpp17"),
            dict(simple_io=False),
            dict(persistent=1),
            dict(persistent=False, checks="compiled+opening"),
            dict(reuse_tree=True),
            dict(checks="compiled+opening"),
            dict(bytes=1),
        ]:
            self.write_report(dict(report, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify.verify(self.out)
        self.write_report(report)
        self.source.write_bytes(self.source.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "submission.rs"):
            verify.verify(self.out)
        self.source.unlink()
        with self.assertRaises(ValueError):
            verify.verify(self.out)

    def test_reject_duplicate_keys_and_unexpected_storage_paths(self):
        report = self.build()
        self.descriptor.write_text(
            '{"checked":true,' + json.dumps(report)[1:], encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify.verify(self.out)
        model, cfg = report["storage"]
        for storage in [
            [],
            [cfg],
            [model, model],
            [model, dict(cfg, path="data/ataxx/other/search.cfg")],
            [dict(model, path="data/ataxx/../model.bin"), cfg],
            [dict(model, path="data/amazons/trial/model.bin"), cfg],
        ]:
            self.write_report(dict(report, storage=storage))
            with self.subTest(storage=storage), self.assertRaises(ValueError):
                verify.verify(self.out)

    def test_reject_relocated_storage_still_bound_to_old_path(self):
        report = self.build()
        folder = (self.out / report["storage"][0]["path"]).parent
        folder.rename(folder.with_name("other"))
        for item in report["storage"]:
            item["path"] = item["path"].replace("/trial/", "/other/")
        self.write_report(report)
        with self.assertRaisesRegex(ValueError, "submission.rs"):
            verify.verify(self.out)

    def test_reject_missing_changed_or_cross_paired_resources(self):
        report = self.build()
        for item in report["storage"]:
            path = self.out / item["path"]
            original = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                verify.verify(self.out)
            changed = original[:-1] + bytes([original[-1] ^ 1])
            path.write_bytes(changed)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify.verify(self.out)
            # A valid file digest alone cannot establish the model/config pairing.
            saved = item["sha256"]
            item["sha256"] = package.digest(changed)
            self.write_report(report)
            with self.assertRaisesRegex(ValueError, "mismatched model"):
                verify.verify(self.out)
            item["sha256"] = saved
            path.write_bytes(original)
            self.write_report(report)

    def test_reject_linked_asset(self):
        report = self.build()
        folder = (self.out / report["storage"][0]["path"]).parent
        outside = self.root / "other"
        folder.rename(outside)
        if sys.platform == "win32":
            # Directory junctions work without the Windows symlink privilege.
            import _winapi

            try:
                _winapi.CreateJunction(str(outside), str(folder))
            except PermissionError:
                self.skipTest("The sandbox disallows junctions")
        else:
            folder.symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "linked"):
            verify.verify(self.out)
