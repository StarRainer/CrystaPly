# Contributing to CrystaPly

For a new game, search algorithm, or model format, open a design discussion
first. Describe the rule or performance constraint and how the change can be
tested. Small fixes can go straight to a pull request.

## Local checks

Run the same checks as [CI](.github/workflows/ci.yml) from the repository root.

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
python -m unittest discover -s training
python -m training configs/amazons.toml
```

Include a regression test for a rule change. For performance results, report the
CPU, build profile, time budget, and positions used. Distinguish fixed-time
games from fixed-count searches.

## Pull requests

- Keep board rules under `games/` and platform protocols under `botzone/`.
- Include the relevant checks and their results in the description.
- Update both README files when changing the quick start.
- Leave credentials, generated submissions, and large training files out of Git.
