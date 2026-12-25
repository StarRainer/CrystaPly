"""Validate a GitHub pull request using its event file and local Git history."""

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
LOCAL_SUFFIXES = (".pyc", ".pyo", ".pyd", ".rs.bk", ".pt", ".pth", ".ckpt", ".onnx", ".safetensors")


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


def metadata_errors(branch, title, body):
    errors = []
    if not BRANCH.fullmatch(branch):
        errors.append("Use a type/lowercase-slug branch, for example feat/match-runner.")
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
        or name in {".env", ".ds_store", "thumbs.db", "id_rsa", "id_ed25519"}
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
    paths = git("diff", "--no-renames", "--diff-filter=ACMT", "--name-only", "-z", f"{base}...{head}")
    for path in paths.split("\0"):
        if path and local_file(path):
            errors.append(f"Remove the local or generated file {ascii(path)} from the PR.")
    return errors


def main():
    # Keep contributor-controlled strings out of shell commands and workflow directives.
    pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))["pull_request"]
    errors = metadata_errors(pr["head"]["ref"], pr["title"], pr.get("body") or "")
    errors.extend(change_errors(pr["base"]["sha"], pr["head"]["sha"]))
    if len(pr["title"]) > 72:
        print("::warning::Prefer a PR title of 72 characters or fewer.")
    for message in errors:
        print(f"PR check failed - {message}", file=sys.stderr)
    if not errors:
        print("PR checks passed.")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
