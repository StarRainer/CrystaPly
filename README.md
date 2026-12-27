# ![CrystaPly](docs/crystaply.svg)

[![CI · main](https://github.com/StarRainer/CrystaPly/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/StarRainer/CrystaPly/actions/workflows/ci.yml)
[![Rust 1.94.1](https://img.shields.io/badge/Rust-1.94.1-ab5537?logo=rust)](rust-toolchain.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-246491?logo=python&logoColor=white)](pyproject.toml)
[![MIT License](https://img.shields.io/badge/License-MIT-147868)](LICENSE)

[简体中文](README.zh-CN.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

CrystaPly is a command-line toolkit for training and playing **[8×8 Amazons](https://wiki.botzone.org.cn/index.php?title=Amazons)**
and **[7×7 Ataxx](docs/ataxx.md)** through self-play. You can run it locally
on a CPU. A Botzone account is only needed to compete online.

**How it learns** · A network suggests moves and predicts the score for
the player to move. Rust uses PUCT tree search to compare moves and
records the visit counts and game result. PyTorch learns from those games and exports a new network
for the next round. Both games use the same search and training code.

| I want to… | Start here |
| --- | --- |
| See a legal move | [Set up a model](#start-with-a-model) and play one turn |
| Run a local match | [Run a pair of games and check the replays](docs/arena.md#run-a-quick-amazons-pair) |
| Train a network | [Amazons](docs/training.md#build-a-small-training-run) or [Ataxx](docs/ataxx.md#train-and-play) |
| Submit a trained player | [Package the source and weights offline](docs/botzone.md#build-a-submission) |

## Start with a model

Open a shell in the repository root. Install Rust with [rustup](https://rustup.rs/).
The workspace pins Rust 1.94.1. **If you already have a matching `best.bin`**,
skip Python setup and initialization. Set the model path in the first-turn
example to your file.

The repository ships without trained weights. To create your own, use
Python 3.11 or later and follow the instructions for your shell.

**PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[neural]"
```

**Bash**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[neural]"
```

Run the line for your game. These commands create untrained weights for
testing and the first round of self-play. You can reuse the file. To
initialize again, choose a new path.

```sh
python -m training.initialize amazons checkpoints/start/amazons.bin --seed 7
python -m training.initialize ataxx checkpoints/start/ataxx.bin --seed 7
```

## Play one turn

### Amazons

**PowerShell**

```powershell
$env:CRYSTAPLY_NN_MODEL = 'checkpoints/start/amazons.bin'
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone
```

**Bash**

```sh
printf '1\n-1 -1 -1 -1 -1 -1\n' | CRYSTAPLY_NN_MODEL=checkpoints/start/amazons.bin \
  cargo run --quiet --release --locked -p crystaply-botzone
```

The first line requests round 1. Six `-1` values tell Black that White
has no previous move. A reply such as `2 0 0 0 1 0` moves a queen from
(2, 0) to (0, 0) and shoots an arrow to (1, 0).

### Ataxx

```powershell
$env:CRYSTAPLY_NN_MODEL = 'checkpoints/start/ataxx.bin'
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

A reply such as `0 0 1 1` clones the stone at (0, 0) into (1, 1).
The [Ataxx guide](docs/ataxx.md) includes the Bash command and rules.
Both players print one legal turn and exit by default. The move can vary.

## From the first move to a trained player

1. [Run a local pair](docs/arena.md#run-a-quick-amazons-pair) with the
   initial Amazons weights. Check that both sides finish without faults.
2. [Generate games and train](docs/training.md#build-a-small-training-run).
   `selfplay.bin` holds the games, `best.pt` holds the PyTorch model and
   `best.bin` runs in Rust. Compare predictions before testing strength.
3. [Build and verify an offline submission](docs/botzone.md#build-a-submission).
   Supply the trained `best.bin`, a [runtime file](docs/training.md#botzone-user-storage)
   and a fresh storage version. Keep model and configuration files private.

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
