"""Read GitHub's merge settings and audit the original PR branch after merge."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

CLEANUP_RETRIES = 6
EXPECTED = {
    "squashMergeAllowed": True,
    "mergeCommitAllowed": False,
    "rebaseMergeAllowed": False,
    "deleteBranchOnMerge": True,
}

QUERY = """
query($owner: String!, $name: String!, $ref: String!) {
  repository(owner: $owner, name: $name) {
    squashMergeAllowed
    mergeCommitAllowed
    rebaseMergeAllowed
    deleteBranchOnMerge
    ref(qualifiedName: $ref) { target { oid } }
  }
}
"""


def repository_state(repository, branch):
    owner, name = repository.split("/", 1)
    # Pass the contributor's branch name as a variable, never as query or shell code.
    data = subprocess.check_output([
        "gh", "api", "graphql", "-f", f"query={QUERY}", "-f", f"owner={owner}",
        "-f", f"name={name}", "-f", f"ref=refs/heads/{branch}",
    ])
    return json.loads(data)["data"]["repository"]


def check_policy(repository, pr):
    head = pr["head"]
    state = repository_state(repository, head["ref"])
    errors = [
        f"Expected {key}={str(expected).lower()} in repository settings."
        for key, expected in EXPECTED.items()
        if state.get(key) is not expected
    ]
    if not pr["merged"]:
        return errors

    # Settings enforce the method. Multiple parents would also expose a merge commit.
    parents = subprocess.check_output([
        "git", "show", "-s", "--format=%P", pr["merge_commit_sha"], "--",
    ]).split()
    if len(parents) != 1:
        errors.append("Expected one parent for the squash commit.")

    if (head.get("repo") or {}).get("full_name") != repository:
        return errors

    # Automatic deletion is asynchronous. A reused name can point to new work.
    for attempt in range(CLEANUP_RETRIES + 1):
        if state["ref"] is None:
            return errors
        if state["ref"]["target"]["oid"] != head["sha"]:
            print("::warning::The source branch has a different tip. Review it separately.")
            return errors
        if attempt < CLEANUP_RETRIES:
            time.sleep(10)
            state = repository_state(repository, head["ref"])
    errors.append("The merged PR branch still exists. Check branch rules and open PRs.")
    return errors


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    errors = check_policy(os.environ["GITHUB_REPOSITORY"], event["pull_request"])
    for error in errors:
        print(f"::error::{error}", file=sys.stderr)
    if not errors:
        print("Merge policy checks passed.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
