# CrystaPly

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

CrystaPly is a Rust engine for turn-based board games. Its first playable
game is [8×8 Amazons on Botzone](https://wiki.botzone.org.cn/index.php?title=Amazons).
Games supply the rules and evaluation. The engine supplies alpha-beta,
UCT and policy-guided search. The default player uses alpha-beta and a
territory heuristic. Neural play is optional.

## Play the first turn

Install Rust with [rustup](https://rustup.rs/). Run one of the following
commands from the repository root. The workspace pins Rust 1.94.1.
This example needs only Rust and runs offline on the CPU.

**PowerShell**

```powershell
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone
```

**Bash**

```sh
printf '1\n-1 -1 -1 -1 -1 -1\n' | cargo run --quiet --release --locked -p crystaply-botzone
```

The first line requests round 1. Six negative ones tell Black that White
has not played yet. A reply such as `2 0 0 0 1 0` moves a queen from (2, 0)
to (0, 0) and shoots an arrow to (1, 0). The chosen move can vary.
The default process prints one reply and exits.

## Next steps

- [Play a local match and check the replay](docs/arena.md). Try a pair of games with colors swapped.
- [Configure the player](docs/botzone.md). Choose a search, a time budget and a process mode.
- [Train a small network](docs/training.md) or [implement another game](docs/architecture.md#extending-the-workspace).

To check the Rust code, run `cargo test --workspace --locked`. The tests
cover all 1,232 legal opening turns and 1,331,198 two-turn sequences.
With Python 3.11 or later, `python -m training configs/amazons.toml`
validates the game metadata using only the standard library.

## Repository

| Path | Purpose |
| --- | --- |
| [engine](engine/) | Shared game interfaces and search algorithms |
| [games/amazons](games/amazons/) | Bitboards, rules, move generation, and regression tests |
| [botzone](botzone/) | Simple I/O adapter for single requests and persistent play |
| [arena](docs/arena.md) | Paired local matches and replay validation |
| [training](training/) and [configs](configs/) | [Configuration checks, training and export](docs/training.md) |

## License

[MIT](LICENSE)
