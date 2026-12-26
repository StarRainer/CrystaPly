# Botzone Simple I/O

The [local adapter](../botzone/src/main.rs) defaults to one request per process
for [Botzone Amazons](https://wiki.botzone.org.cn/index.php?title=Amazons).
It reads the declared history and writes six space-separated coordinates.
The executable makes no network requests.

The [Ataxx binary](ataxx.md) shares the protocol loop and uses four
coordinates. It can load [Ataxx weights](ataxx.md#train-and-play) through
`CRYSTAPLY_NN_MODEL`. The examples below apply to Amazons.

## Build a submission

From the repository root, use Python 3.11+ and the pinned Rust toolchain.
These commands work in PowerShell and Bash with no extra Python packages,
Botzone account or installed Skill. Each build needs an unused directory.

```sh
python -m botzone.package --game Amazons --single-run --out build/amazons
python -m botzone.package --game Ataxx --persistent --out build/ataxx
```

Both games support both modes. Choose `--single-run` for a fresh process
each turn or `--persistent` for a Bot with keep-running enabled on the site.
The selected mode is fixed in the generated source. Omitting the game and
mode builds a single-request Amazons player. A [neural build](training.md#botzone-user-storage)
requires an explicit mode, a model, a runtime file and a storage version.

The [builder](../botzone/package.py) inlines the engine, one game's rules
and its adapter into `submission.rs`. It compiles that source with
`rustc -D warnings -O` in isolation and checks a legal opening. Persistent
builds also exercise both colors over live pipes, check the marker without
closing stdin, and restart from full history. Storage tests remove temporary
copies of the resources to check missing files and in-memory reuse.

Look for `compiled+opening` or `compiled+persistent` and a path to `build.json`.
This file records the game, protocol, checks, input sources and SHA-256
digests. Keep it with `submission.rs` and any `data/` tree. A failed check
produces no checked bundle. To retry, fix the reported problem and choose a
fresh output path if the old one exists.

Baseline checks use a zero search budget to exercise the legal fallback.
The standalone baseline still accepts local search and timing options at
runtime. Storage-backed players read the packaged settings. The checks
establish compatibility with the local protocol. They do not measure strength
or upload files. See [optional deployment](training.md#optional-deployment)
for the handoff.

## Verify a submission

Run the verifier on an existing build directory before passing it to a
deployment tool. Pick the directory you built in the previous step.

```sh
python -m botzone.verify build/ataxx
```

The [verifier](../botzone/verify.py) reads `build.json` and checks the source
size, SHA-256, game, process mode, tree reuse and storage path. For a neural
build it also checks both files' sizes and digests, the model format and the
configuration checksum bound to that model. Older builds without a tree reuse
setting work as long as the source also predates that setting.

On success, stdout contains one JSON object. Use `source` for the absolute
path to the Rust file, `sha256` for its digest, and `game`, `language`,
`protocol` and `persistent` for the Bot settings. Each `storage` item pairs
a local path with a remote name relative to the account's storage root.
Check `storage_status` before continuing.

| Status | Meaning |
| --- | --- |
| `not_required` | This build needs no account files. |
| `not_checked` | Local files passed. [Check storage receipts](training.md#match-storage-receipts) before submission. |
| `receipts_matched` | Saved receipts match the expected account and both files. |

A mismatch exits with a nonzero status and writes an error to stderr.
The command works offline without a Skill or Rust installation. It checks
consistency with the local manifest. It cannot authenticate the bundle,
recheck remote files or submit a Bot.

## Example

The first line is the player's round number `n`. The next `2n − 1` lines
alternate between the opponent's moves and the player's replies. When Black
moves first, the first history line contains six `-1` values.

```text
1
-1 -1 -1 -1 -1 -1
```

Run the example in PowerShell.

```powershell
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone
```

The response format is `x0 y0 x1 y1 x2 y2`. From the top-left corner, x
increases to the right and y increases downward. The three pairs are the
origin, destination, and arrow target. Invalid history returns an error.

## Persistent play

Persistent players already load their model and settings once per process.
To experiment with reusing the search tree too, add `--reuse-tree` to a
`--persistent` package. Amazons requires a neural model for PUCT. Ataxx
can also use the built-in evaluator. The switch is fixed in the generated
source and recorded as `reuse_tree` in the descriptor. The default is off.

For local binaries set both `CRYSTAPLY_KEEP_RUNNING=1` and
`CRYSTAPLY_REUSE_TREE=1`. The session follows the player's actual move and
the opponent's reply. It checks the full new position before retaining a
subtree. A miss, restart, incomplete expansion or exhausted tree starts a
fresh search. Both shots count in Amazons. Ataxx checks the clone source
and retains the repetition history. Single-request players and reanalysis
start with fresh trees. Native CPU self-play has [separate reuse controls](training.md#self-play-reuse).

Set `CRYSTAPLY_KEEP_RUNNING=1` for a local persistent player. Use the
[arena](arena.md) with `--keep-a --keep-b` when both programs use this setting.
Each new process accepts a complete history, even after a midgame restart.
After each move the adapter writes `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<` on
its own line and flushes both lines. Send just the opponent's six coordinates
for each subsequent turn. EOF ends the session. The adapter keeps the board
and neural network in memory and starts a new search clock after each input.
It uses no saved data or global data.

For a [storage-backed submission](training.md#botzone-user-storage), select
the process mode when packaging. Match the Bot's keep-running setting.
The storage-backed player ignores local environment options.

## Search

| Local environment | How a turn is chosen |
| --- | --- |
| Defaults or `CRYSTAPLY_SEARCH=alpha-beta` | Iterative deepening over complete turns with territory evaluation |
| `CRYSTAPLY_SEARCH=uct` | Tree search over individual actions, with up to 64 MiB for edges |
| `CRYSTAPLY_NN_MODEL` set to an [exported model](training.md#inspect-and-use-a-checkpoint) | PUCT with neural evaluation, taking precedence over either search setting |

The default per-turn budget is 900 milliseconds. Set `CRYSTAPLY_TIME_MS=0`
for the first legal turn without search. The arena passes these variables
to both executables. Its separate `--timeout-ms` limit determines forfeits.
Leave time for setup and I/O when choosing the player budget.
