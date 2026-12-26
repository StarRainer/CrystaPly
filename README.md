# CrystaPly

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

CrystaPly is a Rust engine for turn-based board games. It supports
[8×8 Amazons](https://wiki.botzone.org.cn/index.php?title=Amazons) and
[7×7 Ataxx](docs/ataxx.md) on Botzone. Both use the same tree search and
Simple I/O loop. Amazons defaults to alpha-beta with a territory heuristic
and Ataxx defaults to PUCT with a material evaluator. Both can use a trained network.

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

## Play Ataxx

Ataxx takes four coordinates per move. Run Black's first turn in PowerShell.

```powershell
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

See the [Ataxx guide](docs/ataxx.md) for Bash, the repetition rule and
the policy layout. [Train an Ataxx network](docs/ataxx.md#train-and-play)
and load it with `CRYSTAPLY_NN_MODEL`. The default binary still plays Amazons.

## Build a Botzone submission

With Python 3.11+ and the pinned Rust toolchain installed, run either command
from the repository root. Both work offline without an account or a Skill.

```sh
python -m botzone.package --game Amazons --single-run --out build/amazons
python -m botzone.package --game Ataxx --persistent --out build/ataxx
```

The builder compiles `submission.rs` and runs the player before writing
`build.json`. Choose a fresh output directory each time. See the [build
guide](docs/botzone.md#build-a-submission) for process modes, private model
files and optional handoff to a deployment tool.

To [verify an existing build](docs/botzone.md#verify-a-submission) and list
the files and settings for Botzone, run `python -m botzone.verify build/ataxx`
or replace `build/ataxx` with the directory you built.

## Next steps

- [Play a local match and check the replay](docs/arena.md). Try a pair of games with colors swapped.
- [Configure the player](docs/botzone.md). Choose a search, a time budget and a process mode.
- [Train a small network](docs/training.md) or [implement another game](docs/architecture.md#extending-the-workspace).

To check the Rust code, run `cargo test --workspace --locked`. The tests
cover 1,232 opening turns and 1,331,198 two-turn sequences in Amazons,
and 155,888 four-ply sequences in Ataxx.
With Python 3.11 or later, `python -m training configs/amazons.toml`
validates the game metadata using only the standard library.

## Repository

| Path | Purpose |
| --- | --- |
| [engine](engine/) | Shared game interfaces and search algorithms |
| [games/amazons](games/amazons/) | Bitboards, rules, move generation, and regression tests |
| [games/ataxx](games/ataxx/) | Ataxx rules, repetition history, policy encoding and symmetries |
| [botzone](botzone/) | Simple I/O adapters and offline submission builder |
| [arena](docs/arena.md) | Paired local matches and replay validation |
| [training](training/) and [configs](configs/) | [Configuration checks, training and export](docs/training.md) |

## License

[MIT](LICENSE)
