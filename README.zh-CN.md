# CrystaPly

[English](README.md) · [架构设计](docs/architecture.md) · [参与贡献](CONTRIBUTING.md)

CrystaPly 是一套面向多种棋类的 Rust 引擎。首个可玩的游戏是 [Botzone 的 8×8 亚马逊棋](https://wiki.botzone.org.cn/index.php?title=Amazons)。每个棋种负责规则和局面评估，引擎提供 Alpha-Beta、UCT 和策略引导搜索。默认棋手使用 Alpha-Beta 和领地评估，也可以加载神经网络。

## 走出第一手

用 [rustup](https://rustup.rs/) 安装 Rust 后，在仓库根目录选择下面一条命令运行。项目固定使用 Rust 1.94.1。这个例子只需要 Rust，在本机 CPU 上运行，无需 Python 或 Botzone 账号。

**PowerShell**

```powershell
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone
```

**Bash**

```sh
printf '1\n-1 -1 -1 -1 -1 -1\n' | cargo run --quiet --release --locked -p crystaply-botzone
```

第一行的 `1` 表示第 1 回合。第二行的六个 `-1` 告诉黑方，对手还没走过棋。输出如 `2 0 0 0 1 0`，表示将棋子从 (2, 0) 移到 (0, 0)，再向 (1, 0) 射箭。搜索结果可能不同。默认程序走完一手后就会退出。

## 接下来可以做什么

- [运行一组本地换边对局并校验回放](docs/arena.md)，让两个棋手在同一开局下各执一次黑棋。
- [配置棋手](docs/botzone.md)，选择搜索算法、每步用时和长时运行模式。
- [训练一个小模型](docs/training.md)，或阅读[如何接入新棋种](docs/architecture.md#extending-the-workspace)。

运行 `cargo test --workspace --locked` 可检查 Rust 代码。测试覆盖开局的 1,232 种合法走法和双方各走一手的 1,331,198 种序列。检查游戏配置时需另装 Python 3.11 或更高版本，运行 `python -m training configs/amazons.toml` 即可，无需第三方库。

## 目录

| 路径 | 职责 |
| --- | --- |
| [engine](engine/) | 跨游戏共用的接口和搜索算法 |
| [arena](docs/arena.md) | 本地换边对战、回放校验与统计 |
| [games/amazons](games/amazons/) | 位棋盘、规则、走法生成和回归测试 |
| [botzone](botzone/) | 简单交互适配器，支持单次请求和长时运行 |
| [training](training/) 和 [configs](configs/) | [配置检查、模型训练和导出](docs/training.md) |

## 许可证

[MIT](LICENSE)
