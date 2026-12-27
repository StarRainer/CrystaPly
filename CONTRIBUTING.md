# Contributing to CrystaPly

For a new game, search algorithm, or model format, open a design discussion
first. Describe the rule or performance constraint and how the change can be
tested. Small fixes can go straight to a pull request.

## Local checks

Start in the repository root with the pinned Rust toolchain, Python 3.11+
and Ruff 0.14.14. Install the linter with `python -m pip install ruff==0.14.14`.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --all-targets --locked
cargo test --workspace --doc --locked
cargo doc --workspace --no-deps --locked
cargo build --release --workspace --locked
cargo build --release --locked --example reanalyze --example ataxx_reanalyze --example distill --example ataxx_selfplay --example ataxx_teacher --example trace
ruff check training botzone games arena .github/scripts
python -S -m unittest arena.test_duel
python -S -m unittest discover -s botzone
python -m unittest discover -s .github/scripts
python -m unittest discover -s training
python -m training configs/amazons.toml
python -m training configs/ataxx.toml
```

Without the optional Python dependencies, the neural tests are skipped.
For model, export or inference changes, also run the
[CPU training and parity example](docs/training.md#build-a-small-training-run).
For player changes, run a [local pair](docs/arena.md#run-a-quick-amazons-pair)
and check that neither bot forfeits. Build [single-file submissions](docs/botzone.md#build-a-submission)
for both games with `--single-run` and `--persistent`. Use a new output
directory for each build. The commands run offline without an installed Skill.

Include a regression test for a rule change. For performance results, report the
CPU, build profile, time budget, and positions used. Distinguish fixed-time
games from fixed-count searches.

## Pull requests

- Use a branch like `feat/match-runner` and English titles and commit subjects
  like `feat(arena): add a match runner`. See the [accepted types](AGENTS.md#branches-and-review).
- Before pushing, check the commits against an up-to-date base. Substitute
  the upstream ref if your fork uses a different remote.

  ```sh
  python .github/scripts/check_pr.py --base origin/main
  git log --stat origin/main..HEAD
  ```

  The script checks the branch name, commit subjects and filenames in each
  commit, including files deleted later. Review the contents of each commit
  separately. A filename check cannot detect secrets embedded in source.
- Fill in Summary, Changes and Testing in the [template](.github/pull_request_template.md).
  Add Performance for `perf` and `experiment` PRs. Issue links are optional.
- GitHub squash-merges PRs and deletes their source branches automatically.
  A squash creates a new commit, so `git branch --merged main` can miss
  the original branch. Use `git fetch --prune origin` to refresh local
  remote-tracking references. Local branches remain available.
- Keep board rules under `games/` and platform protocols under `botzone/`.
- Update both README files when changing the quick start.
- Leave credentials, generated submissions, and large training files out of Git.

## GitHub checks

The [CI workflow](.github/workflows/ci.yml) runs on pull requests and pushes
to `main`. Use **Run workflow** for an earlier check of a development branch.
The [PR policy](.github/workflows/pr-check.yml) also checks the PR title and
description when opening or editing a PR.

| Required check | What it exercises |
| --- | --- |
| Rust (ubuntu-latest) | Formatting, Clippy, all targets, doctests, release build, Rustdoc links, single-file compilation and paired games in both process modes |
| Rust (windows-latest) | Formatting, Clippy, all targets, doctests, release build and both standalone players in both modes |
| Python checks | Lint, metadata without extra packages, CPU training tests, Rust/PyTorch parity and packaging with generated weights |
| PR policy | Branch, commits, filenames, title, description, squash-only merges and automatic branch deletion settings |

The workflows use generated samples. They require no Botzone account or GPU.

### After a merge

The read-only [merge check](.github/scripts/check_merge_policy.py) runs again
after a merge. It checks for a single parent and gives GitHub a minute to
delete the source branch in this repository. A changed tip produces a warning.
Fork branches are outside this cleanup. A failure after merging calls for
review and leaves the merge intact.

If a branch remains, check protection rules and open PRs first. Intermediate
branches included through another PR need separate review. Before removing
one, verify that its tip is contained in the merged PR's original head and
that the squash included the intended changes. Preserve any newer work.
