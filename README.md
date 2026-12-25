# CrystaPly

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

CrystaPly is a Rust board game engine designed to share search and evaluation
across games. Its first ruleset is [8×8 Amazons on Botzone](https://wiki.botzone.org.cn/index.php?title=Amazons).

The current build replays game histories and searches legal turns using
iterative deepening and a territory evaluation. An optional [neural player](docs/training.md)
uses a policy and value network trained in Python and evaluated in Rust.
The default checks require neither a GPU nor a Botzone account.

## Quick start

Install Rust with [rustup](https://rustup.rs/) and use Python 3.11 or later.
The workspace pins Rust 1.94.1. From the repository root, run

```sh
cargo test --workspace --locked
python -m training configs/amazons.toml
```

The tests check all 1,232 legal opening turns and the 1,331,198 possible
two-turn sequences. The Python command validates the game configuration.

To try the [Botzone adapter](docs/botzone.md), send it the first request for Black.

```sh
printf '1\n-1 -1 -1 -1 -1 -1\n' | cargo run --quiet --locked -p crystaply-botzone
```

In PowerShell, use

```powershell
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --locked -p crystaply-botzone
```

For example, `2 0 0 0 1 0` moves the queen from (2, 0) to (0, 0) and shoots
an arrow to (1, 0). The actual move depends on the search. Use a release
build for matches. Set `CRYSTAPLY_TIME_MS` to change the per-turn budget.
Use `CRYSTAPLY_SEARCH=uct` to try action-level tree search in place of
the default alpha-beta player. See [local comparisons](docs/arena.md).

## Repository

| Path | Purpose |
| --- | --- |
| [engine](engine/) | Shared game interface |
| [games/amazons](games/amazons/) | Bitboards, rules, move generation, and regression tests |
| [botzone](botzone/) | Simple I/O adapter for single requests and persistent play |
| [arena](docs/arena.md) | Paired local matches and replay validation |
| [training](training/) and [configs](configs/) | [Configuration checks, training and export](docs/training.md) |

## License

[MIT](LICENSE)
