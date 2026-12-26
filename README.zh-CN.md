# CrystaPly

[English](README.md) · [架构设计](docs/architecture.md) · [参与贡献](CONTRIBUTING.md)

CrystaPly 是一套面向多种棋类的 Rust 引擎，支持 Botzone 的 [8×8 亚马逊棋](https://wiki.botzone.org.cn/index.php?title=Amazons)和 [7×7 同化棋](docs/ataxx.md)。两个棋种共用树搜索、神经网络训练和简单交互流程。亚马逊棋默认使用 Alpha-Beta 和领地评估，同化棋默认使用 PUCT 和子数评估。两者都可以加载各自的神经网络。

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

## 同化棋

默认程序仍然下亚马逊棋。运行同化棋时指定 `crystaply-ataxx-bot`，每步使用四个坐标。下面是黑方首手的 PowerShell 示例。

```powershell
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

输入和输出的四个数依次是起点和终点的横纵坐标。详见[同化棋的循环规则、策略编码和验证方法](docs/ataxx.md)。按[自对弈训练指南](docs/ataxx.md#train-and-play)生成模型后，将 `CRYSTAPLY_NN_MODEL` 设为同化棋 `best.bin` 的路径即可加载。

## 打包 Botzone 提交文件

装好 Python 3.11 或更新版本和项目指定的 Rust 工具链后，在仓库根目录任选一条命令。打包全程离线，无需账号、Skill 或第三方 Python 库。

```sh
python -m botzone.package --game Amazons --single-run --out build/amazons
python -m botzone.package --game Ataxx --persistent --out build/ataxx
```

第一条生成亚马逊棋的单次运行版，第二条生成同化棋的长时运行版。脚本会编译 `submission.rs`，实际运行并验证走法，通过后才写入 `build.json`。每次请选择新的输出目录。[打包指南](docs/botzone.md#build-a-submission)介绍了如何选择运行模式、单独存放模型和配置，以及交给发版工具的步骤。

运行 `python -m botzone.verify build/ataxx` 可以[离线校验已有的包](docs/botzone.md#verify-a-submission)，并列出提交到 Botzone 所需的文件和设置。请将 `build/ataxx` 换成实际的打包目录。

## 接下来可以做什么

- [运行一组本地换边对局并校验回放](docs/arena.md)，让两个棋手在同一开局下各执一次黑棋。
- [配置棋手](docs/botzone.md)，选择搜索算法、每步用时和长时运行模式。
- [训练一个小模型](docs/training.md)，或阅读[如何接入新棋种](docs/architecture.md#extending-the-workspace)。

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
