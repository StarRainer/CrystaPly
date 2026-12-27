# ![CrystaPly](docs/crystaply.svg)

[![CI · main](https://github.com/StarRainer/CrystaPly/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/StarRainer/CrystaPly/actions/workflows/ci.yml)
[![Rust 1.94.1](https://img.shields.io/badge/Rust-1.94.1-ab5537?logo=rust)](rust-toolchain.toml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-246491?logo=python&logoColor=white)](pyproject.toml)
[![MIT License](https://img.shields.io/badge/License-MIT-147868)](LICENSE)

[English](README.md) · [架构设计](docs/architecture.md) · [参与贡献](CONTRIBUTING.md)

CrystaPly 是一个通过自对弈训练棋手的命令行工具，支持 **[8×8 亚马逊棋](https://wiki.botzone.org.cn/index.php?title=Amazons)** 和 **[7×7 同化棋](docs/ataxx.md)**。用 CPU 就能在本地试跑，只有参加线上比赛才需要 Botzone 账号。

**它如何学会下棋？** 神经网络为合法动作打分，并预测当前行棋方的得分。Rust 用 PUCT 树搜索比较候选动作，记录各动作的访问次数和最终赛果。PyTorch 用这些棋谱训练新模型，再导出给 Rust，开始下一轮自对弈。两种棋共用搜索和训练代码。

| 我想做什么 | 从这里开始 |
| --- | --- |
| 看程序走出第一手 | [准备模型](#准备模型)，发送一次首手请求 |
| 让两个程序对战 | [跑一组换色对局并检查回放](docs/arena.md#run-a-quick-amazons-pair) |
| 训练自己的模型 | [亚马逊棋](docs/training.md#build-a-small-training-run) 或 [同化棋](docs/ataxx.md#train-and-play) |
| 将训练好的棋手提交到 Botzone | [离线打包并校验](docs/botzone.md#build-a-submission) |

## 准备模型

用 [rustup](https://rustup.rs/) 安装 Rust，项目固定使用 Rust 1.94.1。以下命令都在仓库根目录运行。**已有对应棋种的 `best.bin` 时**，可以跳过 Python 安装和初始化，直接把首手示例中的模型路径换成自己的文件。

仓库不附带训练好的权重。首次使用时，请安装 Python 3.11 或更高版本，按所用终端选择下面一组命令。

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

只运行所选棋种对应的那一行。随机初始化的网络可以用来试走和生成第一批自对弈棋谱。权重文件可以重复使用，再次初始化时请换一个输出路径。

```sh
python -m training.initialize amazons checkpoints/start/amazons.bin --seed 7
python -m training.initialize ataxx checkpoints/start/ataxx.bin --seed 7
```

## 走出第一手

### 亚马逊棋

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

第一行的 `1` 表示第 1 回合，第二行的六个 `-1` 告诉黑方对手还没走过棋。回复如 `2 0 0 0 1 0`，表示将棋子从 (2, 0) 移到 (0, 0)，再向 (1, 0) 射箭。

### 同化棋

```powershell
$env:CRYSTAPLY_NN_MODEL = 'checkpoints/start/ataxx.bin'
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

回复如 `0 0 1 1`，表示把 (0, 0) 的棋子复制到 (1, 1)。[同化棋指南](docs/ataxx.md)里有 Bash 命令和规则说明。两个程序默认走完一手就退出，具体走法可能不同。

## 从首手到参赛

1. [运行本地换色对局](docs/arena.md#run-a-quick-amazons-pair)。沿用上面生成的亚马逊棋权重，查看双方是否都能正常完赛。
2. [生成棋谱并训练](docs/training.md#build-a-small-training-run)。`selfplay.bin` 保存棋谱，`best.pt` 是 PyTorch 模型，`best.bin` 供 Rust 加载。先核对两端预测，再测棋力。
3. [离线打包并校验](docs/botzone.md#build-a-submission)。准备训练好的 `best.bin`、[运行配置](docs/training.md#botzone-user-storage)和新的存储版本号。请将模型和配置保存在私有目录。

运行 `cargo test --workspace --locked` 可检查 Rust 代码。测试覆盖亚马逊棋开局的 1,232 种合法走法、双方各走一手的 1,331,198 种序列，以及同化棋前四手的 155,888 种序列。检查游戏配置时需另装 Python 3.11 或更高版本，运行 `python -m training configs/amazons.toml` 即可，无需第三方库。

## 目录

| 路径 | 职责 |
| --- | --- |
| [engine](engine/) | 跨游戏共用的接口和搜索算法 |
| [arena](docs/arena.md) | 本地换边对战、回放校验与统计 |
| [games/amazons](games/amazons/) | 位棋盘、规则、走法生成和回归测试 |
| [games/ataxx](games/ataxx/) | 同化棋位棋盘、循环禁手、动作编码和对称变换 |
| [botzone](botzone/) | 简单交互适配器和离线打包脚本 |
| [training](training/) 和 [configs](configs/) | [配置检查、模型训练和导出](docs/training.md) |

## 许可证

[MIT](LICENSE)
