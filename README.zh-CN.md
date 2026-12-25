# CrystaPly

[English](README.md) · [架构设计](docs/architecture.md) · [参与贡献](CONTRIBUTING.md)

CrystaPly 是一套面向多种棋类游戏的 Rust 引擎。不同游戏独立实现规则，后续可共用搜索和评估模块。首个支持的游戏是 [Botzone 的 8×8 亚马逊棋](https://wiki.botzone.org.cn/index.php?title=Amazons)。

默认使用领地评估和迭代加深搜索。可选的[神经网络棋手](docs/training.md)使用 Python 训练策略和价值网络，由 Rust 在 CPU 上推理。本地基础检查无需 GPU 或 Botzone 账号。

## 快速开始

使用 [rustup](https://rustup.rs/) 安装 Rust，并准备 Python 3.11 或更高版本。工作空间固定使用 Rust 1.94.1。在仓库根目录运行以下命令。

```sh
cargo test --workspace --locked
python -m training configs/amazons.toml
```

Rust 测试会核对开局的 1,232 种完整走法，以及双方各走一手后的 1,331,198 种走法序列。Python 命令负责检查游戏配置。

在 PowerShell 中，可以将黑方首回合的请求传给 [Botzone 适配器](docs/botzone.md)。

```powershell
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --locked -p crystaply-botzone
```

在 Bash 中使用以下命令。

```sh
printf '1\n-1 -1 -1 -1 -1 -1\n' | cargo run --quiet --locked -p crystaply-botzone
```

例如，`2 0 0 0 1 0` 表示将棋子从 (2, 0) 移到 (0, 0)，再向 (1, 0) 射箭。实际输出由搜索决定。对战时请使用 Release 构建，可用 `CRYSTAPLY_TIME_MS` 调整单步预算。

默认使用 Alpha-Beta 搜索。设置 `CRYSTAPLY_SEARCH=uct` 可以尝试分开选择移棋和射箭的树搜索。[本地对战文档](docs/arena.md)介绍了换边测试和基准测试。

## 目录

| 路径 | 职责 |
| --- | --- |
| [engine](engine/) | 跨游戏共用的接口 |
| [arena](docs/arena.md) | 本地换边对战、回放校验与统计 |
| [games/amazons](games/amazons/) | 位棋盘、规则、走法生成和回归测试 |
| [botzone](botzone/) | 简单交互适配器，支持单次请求和长时运行 |
| [training](training/) 和 [configs](configs/) | [配置检查、模型训练和导出](docs/training.md) |

## 许可证

[MIT](LICENSE)
