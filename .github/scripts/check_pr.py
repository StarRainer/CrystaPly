"""Check commits locally before pushing, or validate a pull request event in CI."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TYPES = "feat|fix|perf|refactor|experiment|test|docs|ci|chore"
SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
BRANCH = re.compile(rf"({TYPES})/{SLUG}")
SUBJECT = re.compile(rf"({TYPES})(?:\({SLUG}\))?!?: ([a-z].*)")

LOCAL_DIRS = {
    ".agents", ".codex", ".idea", ".venv", ".vscode", "__pycache__", ".pytest_cache",
    ".ruff_cache", "artifacts", "build", "checkpoints", "datasets", "dist",
    "experiments", "exports", "submissions", "target",
}
LOCAL_FILES = {
    ".env", ".ds_store", "thumbs.db", "id_rsa", "id_ed25519",
    "runtime.json", "search.cfg", "submission.rs",
}
LOCAL_SUFFIXES = (
    ".pyc", ".pyo", ".pyd", ".rs.bk", ".pt", ".pth", ".ckpt", ".onnx",
    ".safetensors", ".bin", ".npz", ".npy",
)


def sections(body):
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).replace("\r\n", "\n")
    parts = re.split(r"(?m)^##[ \t]+(.+?)[ \t]*$", body)
    filled = set()
    for heading, content in zip(parts[1::2], parts[2::2]):
        content = re.sub(r"(?m)^\s*[-*] \[ \].*$", "", content).strip()
        if re.search(r"\w", content) and content.lower().strip(" -*.") not in {
            "todo", "tbd", "n/a", "none", "na", "pending",
        }:
            filled.add(heading.strip().casefold())
    return filled


def branch_errors(branch):
    if BRANCH.fullmatch(branch):
        return []
    return ["Use a type/lowercase-slug branch, for example feat/match-runner."]


def metadata_errors(branch, title, body):
    errors = branch_errors(branch)
    match = SUBJECT.fullmatch(title)
    if not match or title.endswith("."):
        errors.append("Use a conventional English title such as feat(arena): add match runner")
    required = {"summary", "changes", "testing"}
    if match and match[1] in ("perf", "experiment"):
        required.add("performance")
    for missing in sorted(required - sections(body)):
        errors.append(f"Fill in the '## {missing.title()}' section of the PR description.")
    return errors


def local_file(path):
    *dirs, name = path.casefold().split("/")
    return (
        bool(LOCAL_DIRS.intersection(dirs))
        or any(d.endswith(".egg-info") for d in dirs)
        or name in LOCAL_FILES
        or (name.startswith(".env.") and name != ".env.example")
        or name.endswith(LOCAL_SUFFIXES)
    )


def git(*args):
    data = subprocess.check_output(["git", *args, "--"])
    return data.decode("utf-8", errors="replace")


def change_errors(base, head):
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (base, head)):
        raise ValueError("Invalid pull request commit ID")
    errors = []
    log = git("log", "--no-merges", "--format=%h%x09%s", f"{base}..{head}")
    for line in log.split("\n"):
        if line:
            sha, _, subject = line.partition("\t")
            if not SUBJECT.fullmatch(subject) or subject.endswith("."):
                errors.append(f"Commit {sha} needs a conventional subject, e.g. fix: handle empty input")
    # A file deleted in a later commit is still present in the pushed history.
    paths = git(
        "log", "--format=", "--name-only", "-z", "--no-renames", "--diff-filter=ACMT",
        "--diff-merges=first-parent", f"{base}..{head}",
    )
    for path in sorted(set(paths.split("\0"))):
        if path and local_file(path):
            errors.append(f"Remove the local or generated file {ascii(path)} from the commit history.")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="Check committed changes from this ref to HEAD locally")
    args = parser.parse_args()
    if args.base is not None:
        try:
            base = git("rev-parse", "--verify", "--end-of-options", f"{args.base}^{{commit}}").strip()
        except subprocess.CalledProcessError:
            parser.error("Cannot resolve the base commit. Fetch the branch or use a local ref.")
        errors = branch_errors(git("branch", "--show-current").strip())
        errors.extend(change_errors(base, git("rev-parse", "--verify", "HEAD").strip()))
    elif "GITHUB_EVENT_PATH" in os.environ:
        # Keep contributor-controlled data out of commands and workflow directives.
        event = Path(os.environ["GITHUB_EVENT_PATH"])
        pr = json.loads(event.read_text(encoding="utf-8"))["pull_request"]
        errors = metadata_errors(pr["head"]["ref"], pr["title"], pr.get("body") or "")
        errors.extend(change_errors(pr["base"]["sha"], pr["head"]["sha"]))
        if len(pr["title"]) > 72:
            print("::warning::Prefer a PR title of 72 characters or fewer.")
    else:
        parser.error("For local checks, specify --base origin/main")
    for message in errors:
        print(f"PR check failed - {message}", file=sys.stderr)
    if not errors:
        print("Branch and commit checks passed." if args.base is not None else "PR checks passed.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
