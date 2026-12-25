"""Exercise the merge checks without access to a GitHub token or a remote."""

import unittest
from unittest.mock import patch

import check_merge_policy as policy

REPO = "owner/project"
SETTINGS = {
    "squashMergeAllowed": True,
    "mergeCommitAllowed": False,
    "rebaseMergeAllowed": False,
    "deleteBranchOnMerge": True,
}


class MergePolicyTests(unittest.TestCase):
    def setUp(self):
        self.pr = {
            "merged": True,
            "merge_commit_sha": "a" * 40,
            "head": {"ref": "feat/example", "sha": "b" * 40, "repo": {"full_name": REPO}},
        }
        self.present = dict(SETTINGS, ref={"target": {"oid": self.pr["head"]["sha"]}})
        self.state = self.enterContext(patch.object(policy, "repository_state"))
        self.state.return_value = dict(SETTINGS, ref=None)
        self.command = self.enterContext(patch.object(policy.subprocess, "check_output"))
        self.command.return_value = b"single-parent\n"
        self.sleep = self.enterContext(patch.object(policy.time, "sleep"))

    def test_open_pr_requires_all_settings_but_keeps_its_source(self):
        self.pr["merged"] = False
        self.state.return_value = self.present
        self.assertEqual(policy.check_policy(REPO, self.pr), [])
        for field, value in SETTINGS.items():
            for bad in (not value, None):
                with self.subTest(field=field, value=bad):
                    self.state.return_value = {**self.present, field: bad}
                    errors = policy.check_policy(REPO, self.pr)
                    self.assertEqual(len(errors), 1)
                    self.assertIn(field, errors[0])
        self.command.assert_not_called()
        self.sleep.assert_not_called()

    def test_deletion_can_lag_the_merge(self):
        self.state.side_effect = [self.present, dict(SETTINGS, ref=None)]
        self.assertEqual(policy.check_policy(REPO, self.pr), [])
        self.sleep.assert_called_once()

    def test_unchanged_branch_is_reported_after_retries(self):
        self.state.return_value = self.present
        errors = policy.check_policy(REPO, self.pr)
        self.assertIn("still exists", errors[0])
        self.assertEqual(self.sleep.call_count, policy.CLEANUP_RETRIES)

    def test_fork_and_missing_repository_do_not_require_local_cleanup(self):
        self.state.return_value = self.present
        for repo in ({"full_name": "contributor/project"}, None):
            self.pr["head"]["repo"] = repo
            self.assertEqual(policy.check_policy(REPO, self.pr), [])
        self.sleep.assert_not_called()

    def test_branch_reuse_warns_without_failing(self):
        self.state.return_value = dict(SETTINGS, ref={"target": {"oid": "c" * 40}})
        with patch("builtins.print") as output:
            self.assertEqual(policy.check_policy(REPO, self.pr), [])
            self.assertIn("::warning::", output.call_args.args[0])
        self.sleep.assert_not_called()

    def test_merge_commit_with_two_parents_is_reported(self):
        self.command.return_value = b"parent-one parent-two\n"
        errors = policy.check_policy(REPO, self.pr)
        self.assertIn("one parent", errors[0])
        self.assertIn(self.pr["merge_commit_sha"], self.command.call_args.args[0])
