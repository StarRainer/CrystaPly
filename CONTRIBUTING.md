# Contributing to CrystaPly

For a new game, search algorithm, or model format, open a design discussion
first. Describe the rule or performance constraint and how the change can be
tested. Small fixes can go straight to a pull request.

## Local checks

Run these checks from the repository root. The [CI workflow](.github/workflows/ci.yml)
uses Ruff 0.14.14 and also compiles a single-file Botzone submission on Linux.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --workspace --locked
ruff check training .github/scripts
python -m unittest discover -s .github/scripts
python -m unittest discover -s training
python -m training configs/amazons.toml
```

Include a regression test for a rule change. For performance results, report the
CPU, build profile, time budget, and positions used. Distinguish fixed-time
games from fixed-count searches.

## Pull requests

- Use a branch like `feat/match-runner` and English titles and commit subjects
  like `feat(arena): add a match runner`. See the [accepted types](AGENTS.md#branches-and-review).
- Fill in Summary, Changes and Testing in the [template](.github/pull_request_template.md).
  Add Performance for `perf` and `experiment` PRs. Issue links are optional.
- Keep board rules under `games/` and platform protocols under `botzone/`.
- Update both README files when changing the quick start.
- Leave credentials, generated submissions, and large training files out of Git.
