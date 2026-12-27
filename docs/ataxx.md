# Botzone Ataxx

Run the [Ataxx player](../botzone/src/ataxx.rs) from the workspace root.
The shared PUCT search runs offline on a CPU. Set `CRYSTAPLY_NN_MODEL`
to an Ataxx model. The examples use the [initial weights](../README.md#start-with-a-model).
The player reads the weights once and rejects missing or incompatible files.

```powershell
$env:CRYSTAPLY_NN_MODEL = 'checkpoints/start/ataxx.bin'
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

```sh
printf '1\n-1 -1 -1 -1\n' | CRYSTAPLY_NN_MODEL=checkpoints/start/ataxx.bin cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

The four integers are `x0 y0 x1 y1`, with coordinates from 0 through 6.
Black starts at (0,0) and (6,6). White starts at (0,6) and (6,0).
For example, `0 0 1 1` clones Black's corner stone to (1,1).

## Process modes

The [shared protocol](../botzone/src/protocol.rs) reads the round number
`n` followed by `2n − 1` lines of history. Only the first line of Black's
history can be the four negative ones in the example. White's first line
contains Black's move. Set `CRYSTAPLY_TIME_MS` for a local search budget
(default 900 ms). Zero uses the first legal action without inference.

By default the process exits after one reply. With `CRYSTAPLY_KEEP_RUNNING=1`,
it prints `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<` after the reply, flushes,
and waits for the opponent's next four coordinates. After a restart,
supply the full history. Replaying the moves restores the repetition state.

## Rules and scoring

The [game description](https://wiki.botzone.org.cn/index.php?title=Ataxx)
defines the 7×7 board. Clones keep the source, jumps vacate it, and both
convert adjacent opponents. Moves use Chebyshev distance. The
[platform judge](https://www.botzone.org.cn/game/Ataxx) is available
under the judge source button after login. Two implementation details
matter when generating training targets.

- The judge records each placement before converting its neighbors.
  Returning to a snapshot is possible, but replaying a previously seen
  transition from that snapshot is illegal. A clone increases total
  occupancy, so the [board](../games/ataxx/src/board.rs) discards snapshots
  from before the last clone. A search cache keyed only by the two sets
  of stones would miss history-dependent moves and the ply count.
- The wiki describes a 400-turn limit. The reviewed judge checks for more
  than 800 input log entries, two per move. This implementation therefore
  scores a still-mobile position after ply 401. Recheck `MAX_PLIES` when
  the judge changes.

A player without physical moves ends the game. If only one side can move,
it receives the empty squares. At the ply limit with both sides mobile,
count occupied squares alone. A tie is a draw. `Board::outcome` and search
values use the side to move, even after the last action. The blocked side
can win on material. There is no pass.

## Policy layout

`Board::planes()` returns own, opponent and empty masks with bit `7*y+x`.
The policy is a `[17, 7, 7]` tensor with 833 slots. This shape also appears
in [an independent AlphaZero implementation for Ataxx](https://github.com/mingi-sid/ataxx-ai).
Use the [Rust mapping](../games/ataxx/src/action.rs) to determine the order.

| Plane | Index within the plane | Meaning |
| --- | --- | --- |
| 0 | Destination | Clone from any adjacent friendly stone |
| 1–16 | Destination | Jump from the specified source offset relative to that destination |

Source offsets scan the outer ring of a 5×5 square in row-major order.
Only 529 slots describe on-board geometry. Always mask using
`Game::legal_actions` before normalizing scores. The mask also excludes
occupied targets, unavailable sources and forbidden replies. A clone
has one target for all equivalent origins. Use `Board::play` to check a
concrete source in a replay and `Board::coordinates` to emit one.

Apply the same `Symmetry` to a position and each action before indexing
visit counts. This rotates or reflects both ends of jumps and retains the
history needed to compute the mask. The [network](../games/ataxx/src/neural.rs)
takes eight bit planes in order. They contain own stones, opposing stones,
empty squares, own and opposing clone destinations, own and opposing jump
destinations, and the board mask. Reach is geometric. Search filters out
forbidden transitions using history. Plane 17 of the output gives the
value logit averaged over all 49 cells. Search receives a value in [−1, 1].

## Train and play

Install the [training dependencies](training.md#build-a-small-training-run)
first. Run these small CPU checks from the workspace root. On Windows add
`.exe` to Rust executable paths. Use fresh filenames on each run.

```sh
cargo build --release --locked -p crystaply-ataxx --examples
python -m training.initialize ataxx checkpoints/first-seed.bin --seed 7
python -m training.generate ataxx datasets/first --generator target/release/examples/ataxx_selfplay --start 0 --games 40 --visits 32 --workers 2 --model checkpoints/first-seed.bin
python -m training.fit --game ataxx datasets/first/selfplay.bin --device cpu --output checkpoints/first
python -m training.parity target/release/examples/ataxx_infer checkpoints/first
python -m training.generate ataxx datasets/second --generator target/release/examples/ataxx_selfplay --start 40 --games 40 --visits 8 --workers 2 --model checkpoints/first/best.bin
python -m training.fit --game ataxx datasets/second/selfplay.bin --device cpu --resume checkpoints/first/best.pt --output checkpoints/second
python -m training.parity target/release/examples/ataxx_infer checkpoints/second
```

`ataxx_selfplay FILE START_ID GAMES VISITS WORKERS MODEL` uses
neural PUCT for both players. The model path is required.
The generator records random opening moves for replay and skips their
training targets. Thereafter it samples from visit counts, using a proven
result when available. A proven win or draw puts all target mass on the
selected action. The [reader](../training/ataxx.py) verifies the full
action list, played moves and final result before caching the shard. Each
target uses the player to move, with a draw worth 0.5. Use
[`training.ataxx.samples()`](training.md#search-evidence-and-training-targets)
to inspect raw visits, proofs and recommendations alongside those labels.
The reader accepts `CPAX02` and `CPAX03` games. Regenerate older shards.

For [search reanalysis](training.md#reanalyze-training-decisions), keep
`manifest.json` beside each shard and use `ataxx_reanalyze` with an
exported model. The worker replays the random opening and all later
moves so that circular bans match the actual game.

The [shared sampler](../training/selfplay.rs) supports several schedules.
Count turns from zero, including the opening. Each Ataxx turn is one move.
`--deepen BEFORE ONE_IN FACTOR` multiplies the search budget by `FACTOR`
on one in `ONE_IN` decisions on average before turn `BEFORE`.
`--sharpen AFTER ONE_IN` samples proportionally on one in `ONE_IN` decisions
from turn `AFTER` onward and otherwise plays the most visited action.
It keeps the full search target. Proven results still take priority.
Omitting these switches preserves the default random sequence.

Keep game IDs disjoint. IDs divisible by 20 are held out as full games.
`--resume` initializes a fresh optimizer. The shared trainer supports
augmentation, global context, [growth and distillation](training.md).
Arrow and territory targets apply only to Amazons. The Rust signatures
`CPAXNET1` and `CPAXNET2` identify plain and context models. Check parity
for each export before comparing strength under matched search budgets.

To try the second checkpoint in PowerShell, run both lines together.

```powershell
$env:CRYSTAPLY_NN_MODEL = 'checkpoints/second/best.bin'
@('1', '-1 -1 -1 -1') | cargo run --quiet --release --locked -p crystaply-botzone --bin crystaply-ataxx-bot
```

To [package Ataxx offline](botzone.md#build-a-submission), supply the
selected model, a private runtime file and a new storage version.

## Verify a match log

Build `cargo build --release --locked -p crystaply-ataxx --example ataxx_replay`.
Pipe the chronological moves for both colors to
`target/release/examples/ataxx_replay`. Use one `x0 y0 x1 y1` move per
line, include the opening, and separate games with a blank line. Omit
round numbers, first-player sentinels and process markers.

For each completed game the verifier prints the number of plies and the
result from Black's perspective (`1`, `0`, or `-1`). A nonzero exit code
means the stream is invalid or incomplete. Forfeits such as timeouts
must be adjudicated separately by the match runner.

## Checks

```sh
cargo test --locked -p crystaply-ataxx -p crystaply-engine -p crystaply-botzone
python -m training configs/ataxx.toml
```

The [rule tests](../games/ataxx/tests/rules.rs) compare an independent
cell-by-cell implementation against the bitboards. The opening has
16, 256, 6,460 and 155,888 distinct action sequences at depths 1 to 4.
The adapter tests exercise restarts for each color and reject invalid
input before starting a search.
