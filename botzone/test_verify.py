"""Exercise the offline handoff with synthetic builds and saved JSON receipts."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from botzone import package, verify
from botzone.test_package import build_inputs

ACCOUNT = "a" * 24


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "build with spaces"
        self.descriptor = self.out / "build.json"
        self.source = self.out / "submission.rs"

    def build(self, *, persistent=True):
        args = build_inputs(self.root, persistent=persistent)
        args.out = self.out
        result = "compiled+persistent" if persistent else "compiled+opening"
        with (
            patch.object(package, "compile_source", return_value=result),
            patch.object(package, "git_info", return_value={}),
        ):
            return package.build(args)

    def write_report(self, report):
        self.descriptor.write_text(json.dumps(report), encoding="utf8")

    def receipts(self, report, *, legacy=False):
        paths = []
        for item in report["storage"]:
            path = self.root / (Path(item["path"]).name + ".json")
            row = dict(
                action="upload",
                remote=item["path"].removeprefix("data/"),
                bytes=item["bytes"],
                sha256=item["sha256"],
                dry_run=False,
                verified=True,
            )
            if legacy:
                row["author_id"] = ACCOUNT
            else:
                row.update(
                    account_id=ACCOUNT,
                    verification="remote_sha256",
                    uploaded=True,
                    reused=False,
                )
            path.write_text(json.dumps(row), encoding="utf8")
            paths.append(path)
        return paths

    def test_single_run_verifies_offline_and_rejects_a_model_free_build(self):
        report = self.build(persistent=False)
        with patch.object(subprocess, "run", side_effect=AssertionError):
            result = verify.verify(self.out)
        self.assertEqual(result["storage_status"], "not_checked")
        self.assertFalse(result["persistent"])
        self.assertEqual(len(result["storage"]), 2)
        source = self.source.read_bytes().replace(
            package.storage_binding("data/ataxx/trial"), package.DATA_MARKER
        )
        self.source.write_bytes(source)
        self.write_report(
            dict(report, storage=[], sha256=package.digest(source), bytes=len(source))
        )
        with self.assertRaisesRegex(ValueError, "one model"):
            verify.verify(self.out)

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
        model, cfg = self.receipts(report, legacy=True)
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

    def test_current_upload_reuse_and_read_only_verification(self):
        model, cfg = self.receipts(self.build())
        row = json.loads(model.read_text(encoding="utf8"))
        checked = dict(row, action="verify")
        del checked["uploaded"], checked["reused"]
        for receipt in [
            row,
            dict(row, author_id=ACCOUNT),
            dict(row, uploaded=False, reused=True),
            checked,
            dict(checked, uploaded=None, reused=None, reconciled=True),
        ]:
            with self.subTest(receipt=receipt):
                model.write_text(json.dumps(receipt), encoding="utf8")
                result = verify.verify(self.out, ACCOUNT, [cfg, model])
                self.assertEqual(result["storage_status"], "receipts_matched")

    def test_legacy_receipt_must_not_contradict_remote_verification(self):
        model, cfg = self.receipts(self.build(), legacy=True)
        upload = json.loads(model.read_text(encoding="utf8"))
        check = dict(upload, action="verify")
        del check["dry_run"]
        for row in [
            dict(upload, verification="local_only"),
            dict(upload, uploaded=False, reused=False),
            dict(upload, uploaded=True, reused=True),
            dict(upload, reused=0),
            dict(check, verification="local_only"),
            dict(check, uploaded=True),
        ]:
            model.write_text(json.dumps(row), encoding="utf8")
            with self.subTest(row=row), self.assertRaises(ValueError):
                verify.verify(self.out, ACCOUNT, [model, cfg])

    def test_reject_preview_uncertain_upload_or_conflicting_account(self):
        model, cfg = self.receipts(self.build())
        row = json.loads(model.read_text(encoding="utf8"))
        for receipt in [
            {k: v for k, v in row.items() if k != "account_id"},
            {k: v for k, v in row.items() if k != "verification"},
            {k: v for k, v in row.items() if k != "uploaded"},
            {k: v for k, v in row.items() if k != "reused"},
            dict(row, author_id="b" * 24),
            dict(row, account_id="b" * 24, author_id=ACCOUNT),
            dict(row, dry_run=True, uploaded=False, reused=True),
            dict(row, dry_run=0),
            dict(row, uploaded=1),
            dict(row, reused=0),
            dict(row, uploaded=None, reused=None),
            dict(row, uploaded=False, reused=False),
            dict(row, uploaded=True, reused=True),
            dict(row, verification="local_only"),
            dict(
                row,
                action="verify",
                uploaded=None,
                reused=None,
                verification="unverified",
            ),
            dict(row, action="verify", uploaded=None, reused=None, dry_run=True),
        ]:
            model.write_text(json.dumps(receipt), encoding="utf8")
            with self.subTest(receipt=receipt), self.assertRaises(ValueError):
                verify.verify(self.out, ACCOUNT, [model, cfg])

    def test_reject_partial_duplicate_and_mismatched_receipts(self):
        model, cfg = self.receipts(self.build(), legacy=True)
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
        report = self.build()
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
