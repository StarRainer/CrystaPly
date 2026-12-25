# Working on CrystaPly

## Before development

- For new functionality, algorithms, public interfaces, or architectural changes,
  discuss the approach, trade-offs, and acceptance tests with the maintainer
  before implementation. Use decisions already made in the conversation.
  A request for an explanation or design review does not authorize coding.
- Keep one-off research scripts in the system temporary directory. Use
  `target/` for build outputs and `artifacts/` for local experiment results.
  Keep private Botzone sources, credentials, model weights, and local skills
  outside version control.

## Project boundaries

- `engine/` owns the shared game interfaces. Keep rules, board representations,
  and action encodings in `games/<game>/`. Keep platform I/O in `botzone/`.
- Query `Game::to_move()` to decide whose perspective a value uses. In Amazons,
  moving a queen and shooting an arrow belong to the same player. The vacated
  square is a legal arrow target.
- Keep training metadata in `configs/` aligned with the Rust rules. Update both
  README files if the quick start changes.
- Use the Rust toolchain pinned in `rust-toolchain.toml` and Python 3.11+.
  Run the relevant [local checks](CONTRIBUTING.md#local-checks) and report
  results, failures, and anything skipped. Add regression tests for rule changes.
  When the adapter or crate layout changes, use the repository's
  [offline packager](docs/botzone.md#build-a-submission) for both games and
  process modes. Keep compilation, resource layout and smoke tests here.
  Platform tools consume the finished bundle. No account is needed to build.

## Branches and review

- Start a focused branch from current `main` unless work depends on a known
  unmerged branch. Use `<type>/<lowercase-slug>`. Allowed types are `feat`,
  `fix`, `perf`, `refactor`, `experiment`, `test`, `docs`, `ci`, and `chore`.
- Use English for code comments, commit subjects and PRs. Format non-merge
  commits and PR titles as `type(scope): imperative summary`. Scope is optional.
  Use `!` before the colon for a breaking change. Start the summary with a
  lowercase verb, omit the final period, and aim for at most 72 characters.
- Follow the [PR template](.github/pull_request_template.md). Include Summary,
  Changes and Testing. Issues are optional. Use a draft for unfinished work.
  Include Performance for `perf` and `experiment` PRs. Report the baseline,
  hardware, build, sample size, and time or search budget. For strength claims,
  include paired openings, side swaps, win/draw/loss counts, uncertainty,
  timeouts and illegal moves. State when evidence is missing.
- Review the diff before committing. Commit, push, or open a PR only within
  the user's authorization. Keep changes off `main` until reviewed. Use squash
  merge after required checks pass. Merging, publishing releases, or submitting
  a Bot to Botzone each requires explicit user authorization.
