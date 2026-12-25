"""Regression tests for PR metadata and file selection."""

import unittest
from pathlib import Path
from unittest.mock import patch

from check_pr import change_errors, local_file, metadata_errors

BODY = "## Summary\nSupport local games.\n## Changes\nAdd a runner.\n## Testing\nUnit tests passed."


class PolicyTests(unittest.TestCase):
    def test_normal_and_breaking_titles(self):
        for title in ("feat: add a runner", "refactor(arena)!: rename the runner"):
            self.assertEqual(metadata_errors("feat/match-runner", title, BODY), [])

    def test_reject_bad_branch_and_title(self):
        self.assertEqual(len(metadata_errors("new_stuff", "Update things", BODY)), 2)
        self.assertTrue(metadata_errors("docs/guide", "docs: update guide.", BODY))

    def test_template_and_placeholders_do_not_count(self):
        template = Path(__file__).resolve().parents[1] / "pull_request_template.md"
        title = "ci: add required checks"
        self.assertEqual(len(metadata_errors("ci/checks", title, template.read_text(encoding="utf8"))), 3)
        for stub in ("", "TODO", "N/A", "- [ ] run tests", "<!-- add results -->"):
            body = BODY.replace("Unit tests passed.", stub).replace("\n", "\r\n")
            self.assertEqual(len(metadata_errors("ci/checks", title, body)), 1)

    def test_performance_evidence(self):
        for kind in ("perf", "experiment"):
            args = (f"{kind}/movegen", f"{kind}: improve move generation")
            self.assertTrue(metadata_errors(*args, BODY))
            self.assertFalse(metadata_errors(*args, BODY + "\n## Performance\nSee benchmark run 42."))

    def test_local_and_public_paths(self):
        for path in (
            ".env", "a/.env.dev", "target/app", "net.onnx", ".agents/skills/a", "a/b.pyc",
            "tmp/model.BIN", "search.cfg", "user/runtime.json", "submission.rs", "cache.npz",
        ):
            self.assertTrue(local_file(path))
        for path in ("a/.env.example", "tests/test.py", "src/target.rs", ".github/workflows/ci.yml"):
            self.assertFalse(local_file(path))

    @patch("check_pr.git")
    def test_commits_and_changed_paths(self, git):
        git.side_effect = ["abc1234\tfix: handle empty input\ndef5678\twip\n", "src/a.py\0.env\0"]
        errors = change_errors("a" * 40, "b" * 40)
        self.assertEqual(len(errors), 2)
        self.assertIn("def5678", errors[0])
        self.assertIn(".env", errors[1])
        self.assertIn("--no-merges", git.call_args_list[0].args)
        self.assertIn("--no-renames", git.call_args_list[1].args)
        self.assertIn("--diff-filter=ACMT", git.call_args_list[1].args)

    @patch("check_pr.git")
    def test_paths_from_earlier_commits_are_reported_once(self, git):
        git.side_effect = ["", "model.bin\0README.md\0model.bin\0"]
        errors = change_errors("a" * 40, "b" * 40)
        self.assertEqual(len(errors), 1)
        self.assertIn("model.bin", errors[0])
        self.assertEqual(git.call_args.args[0], "log")
        self.assertIn("--diff-merges=first-parent", git.call_args.args)
        self.assertIn("a" * 40 + ".." + "b" * 40, git.call_args.args)
