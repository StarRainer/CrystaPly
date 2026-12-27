# Local matches

## Run a quick Amazons pair

Use the [initial Amazons weights](../README.md#start-with-a-model) or
substitute your own `best.bin`. Build both programs from the repository root.

```sh
cargo build --workspace --release --locked
```

The following examples run the same player on both sides with a short
time budget. In a fresh shell, pick the command for your platform and
a new output directory. Use only trusted executables because they run
with your account's permissions.

**PowerShell**

```powershell
$bot = '.\target\release\crystaply-botzone.exe'
$arena = '.\target\release\crystaply-arena.exe'
$oldBudget = $env:CRYSTAPLY_TIME_MS
$oldModel = $env:CRYSTAPLY_NN_MODEL
try {
    $env:CRYSTAPLY_NN_MODEL = 'checkpoints/start/amazons.bin'
    $env:CRYSTAPLY_TIME_MS = '20'
    & $arena $bot $bot artifacts/check --seed 43
    & $arena --report artifacts/check
} finally {
    $env:CRYSTAPLY_TIME_MS = $oldBudget
    $env:CRYSTAPLY_NN_MODEL = $oldModel
}
```

**Bash**

```sh
bot=target/release/crystaply-botzone
CRYSTAPLY_NN_MODEL=checkpoints/start/amazons.bin CRYSTAPLY_TIME_MS=20 target/release/crystaply-arena "$bot" "$bot" artifacts/check --seed 43
target/release/crystaply-arena --report artifacts/check
```

Look for `pairs=1` and `faults_A=0 faults_B=0`. This checks that both games
finished and replayed cleanly. Two games cannot establish playing strength.

## Choose openings

A is player 0 and B is player 1. Each pair uses the same sequence of uniformly
sampled legal turns twice with colors swapped. The seed, pair index and number
of initial turns (`--plies`, default 2, range 0 to 8) determine that sequence.
For the standard opening use `--plies 0`. Use disjoint `--start` indices to
split a run. Each game creates a new TSV file and refuses to overwrite an
existing game. Keep separate builds and settings in different directories.

## Process protocol

For a fast persistent smoke test in Bash, use the same release build.

```sh
bot=target/release/crystaply-botzone
CRYSTAPLY_NN_MODEL=checkpoints/start/amazons.bin CRYSTAPLY_KEEP_RUNNING=1 CRYSTAPLY_TIME_MS=20 target/release/crystaply-arena \
  "$bot" "$bot" artifacts/keep --keep-a --keep-b --seed 43
target/release/crystaply-arena --report artifacts/keep
```

The default is the [single-request protocol](botzone.md). Use `--keep-a`
or `--keep-b` for persistent processes. The first request includes the full
history, including both players' prescribed opening turns. Later requests
contain only the opponent's last turn. Persistent players must flush a move
line and the `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<` marker on a separate line. Both the move and marker require a terminating newline.
Diagnostic lines before the marker are discarded. Replies are bounded to
8 KiB. A player that only understands the standard initial position must
use `--plies 0` or a local opening adapter.

`--timeout-ms` sets a common wall-clock limit per turn, default 1000.
Timing starts just before sending the request and ends on receipt of the
response including any marker. Process creation is outside the clock.
The arena starts each persistent bot just before its first request, so
waiting for the opponent's opening move cannot use up its own search time.
Failure to launch stops the run. A timeout, malformed response or illegal
turn loses the game. A player without a legal move loses normally.

## Checking results

The TSV stores the pair and starting side, opening, legal turns, elapsed
microseconds and result. The reporter replays each game, checks paired
openings, side to move, times, terminal losses and completeness. It flags
forfeits separately. Recorded fault reasons rely on live adjudication.
The 95% percentile bootstrap resamples whole opening pairs 10,000 times.
It omits an interval for constant pair scores. Use varied openings, a
predeclared sample size and independent test seeds for strength estimates.
Record the build, hardware and budget with results. Keep raw logs local.

## Measure search on fixed trajectories

Run `cargo build --release --locked --example trace`. The examples use the
[first Ataxx model](ataxx.md#train-and-play). Supply one legal
complete turn per line from the initial board. Separate games with a blank
line. The program searches both seats and advances by the scripted moves
even when they differ from its recommendations. It never sends scripted
moves to a running player.

```sh
printf '0 0 1 1\n6 0 5 1\n1 1 2 2\n' | target/release/examples/trace ataxx checkpoints/first/best.bin reuse new 128 --verify
```

Use a matching exported model. Choose `amazons` or `ataxx`, then the path,
`cold` or `reuse`, and a budget. `new N` adds N simulations, `total N` tops
up child visits to N and `ms N` sets the time in milliseconds. For finite
work, `--verify` repeats a cold search with the same effective visit count
and checks the entire ordered root distribution, value, proof and turn.
Performance runs should omit it.

Each JSON line reports the actual and proposed policy IDs, elapsed time,
evaluations, new simulations, inherited visits, migration time and reason.
An inherited root includes its first expansion. Count only subsequent visits
toward work saved. Include misses in the timing denominator. Separate the
first request per seat, early proofs and any overshoot of the total target.
The node allocation estimate excludes process, model and allocator overhead.
A trace measures search cost and cannot establish playing strength.

## Compare trusted players with an independent referee

The standard-library referee uses the Python rules for both games. Use two
local binaries, a model matching the game, and a new private destination.
The example uses a release build and the [first Ataxx model](ataxx.md#train-and-play).

```sh
bot=target/release/crystaply-ataxx-bot
python -S -m arena.duel ataxx "$bot" "$bot" artifacts/paired-check \
  --model checkpoints/first/best.bin --seed 451 --pairs 2 \
  --time-ms 10 --timeout-ms 500 --reuse-b
```

The second player is the candidate. Each pair shares a seeded opening and
swaps colors in randomized order. The referee samples legal actions
uniformly for up to four opening plies. For Amazons it samples a queen move
then an arrow. If an opening already ends the game, the referee redraws
the entire prefix from the same random stream. The plan records this as
`uniform-legal-actions-v2`. Valid first draws retain their original moves.

For local compatibility tests, select `--single-a`,
`--single-b` or `--restart N` to reset both sessions every N played turns.
Persistent mode sends the full history on the first request of each session.

The outer deadline starts immediately before writing the request. It covers
blocked writes, the response and the persistent marker. A protocol error,
illegal move or timeout loses the game for the responsible seat. The
referee checks each saved game against the plan, timing and raw responses
before scoring. An ambiguous exchange stops the run. Each response capture
is capped at 4096 bytes. Keep these records private.

`plan.json` freezes both executable digests, model digest, budget, opening
seeds, order and stopping rule before play. Individual game files record
all moves, process exits and monotonic timestamps in nanoseconds. The
summary reports candidate wins, draws and losses by seat and paired points
(win 1, draw 0.5, loss 0). The exploratory interval resamples whole pairs
20,000 times. It is descriptive and cannot decide whether to enable reuse.

The JSON report counts each opening once per pair. It reports the number
of distinct openings and complete move sequences, repeats beyond the first
occurrence, and pairs with identical histories after swapping colors.
Faults count in the score but their partial histories are excluded from
trajectory counts. `sweeps` counts pairs won in both colors.

### Optional confirmation

Choose one candidate, a separate random seed and a maximum number of pairs
in advance. Keep conditions stable and pairs independent. Use `--confirm`
only once per planned comparison. The command stops at the first complete
pair supporting a mean above 0.48 or at the cap. Add `--superiority` before
starting to continue toward 0.50. A fault invalidates the series. Missing
or ambiguous evidence, repeated testing, shared load or correlated openings
preclude an inference. Do not pool partial or exploratory runs or reset the
error allowance after an interruption.

For each threshold m the [test](../arena/paired.py) uses a weighted sum of
three products over paired scores X. Each step multiplies the three terms
by `exp(0.05*(X-m)-0.05²/8)`, `1+0.4*(X-m)` and `1+1.8*(X-m)`.
The terms start at 0.5, 0.25 and 0.25. Under the bounded-mean null each
factor has conditional expectation at most one. A crossing of 80 uses a
one-sided error allowance of 1/80 per game. Both thresholds use the same
decreasing statistic. The stronger crossing implies the weaker one. See
[Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686) for background.
A capped run without a crossing is inconclusive. Keep the opening
distribution, workload and any stopping decisions with the report.

## Compare an Ataxx teacher with a native model

Use `arena.teacher` to compare a frozen teacher with an Ataxx `best.bin`
under the same Rust PUCT implementation. For a [local Rust export](training.md#run-a-wide-teacher-in-rust),
pass `--native`. This path needs only Rust and the Python standard library.
For a PyTorch `best.pt`, install the neural dependencies and pass
`--checkpoint`. Use trusted local files.

The opponent is the [first Ataxx model](ataxx.md#train-and-play).
For the [teacher](training.md#distill-a-larger-network), train with
`--game ataxx` on `datasets/first/selfplay.bin` and set
`--output checkpoints/ataxx-teacher`. For native play, run
`python -m training.export checkpoints/ataxx-teacher/best.pt checkpoints/ataxx-teacher/best.bin`.

Create a text file such as `openings.txt` with one unique starting position
per line. Write a dash for the initial board. Otherwise separate four-coordinate
turns with commas. Both implementations replay the full history.

```text
-
0 0 1 0,0 6 1 6
```

The following commands use Bash. On Windows add `.exe` to the worker path.
Choose a new output directory for each run.

```sh
cargo build --release --locked --example ataxx_teacher
python -m arena.teacher --worker target/release/examples/ataxx_teacher \
  --native checkpoints/ataxx-teacher/best.bin --opponent checkpoints/first/best.bin \
  --openings openings.txt --out artifacts/teacher-native --time-ms 100
python -m arena.teacher --worker target/release/examples/ataxx_teacher \
  --checkpoint checkpoints/ataxx-teacher/best.pt --opponent checkpoints/first/best.bin \
  --openings openings.txt --out artifacts/teacher-fixed --visits 128
python -m arena.teacher --worker target/release/examples/ataxx_teacher \
  --checkpoint checkpoints/ataxx-teacher/best.pt --opponent checkpoints/first/best.bin \
  --openings openings.txt --out artifacts/teacher-timed --time-ms 100 --backend cuda-graph
```

* `--visits` caps simulations after root expansion. Proofs can stop earlier.
  A PyTorch teacher batches leaves from independent games on `torch-cpu` by default.
  Queue time includes work on other games. There is no per-turn time forfeit.
  To validate the bridge, pass matching `best.pt` and `best.bin` from one
  deployable model and add `--check-inference` to compare every leaf.
* `--time-ms` runs one decision at a time with batch size one. The search
  clock includes any external inference round trip. Loading and warmup precede the clock.
  A search reaching one second loses, even if it returns a legal move.
  A stalled worker aborts the run. The native opponent always uses the CPU.
  Separate GPU versus CPU results from tests on the deployment hardware.
* Native matches run serially in one Rust process. The watchdog allows
  `--timeout` seconds per opening pair for the whole native job. For an
  external backend it bounds the time without protocol progress.
* Both searches start fresh each turn, without training exploration. The
  teacher plays both colors from each opening. In `report.json`, `wdl` lists
  wins, draws and losses for the teacher. Only wins count toward `win_rate`.
  The interval resamples opening pairs and is omitted for constant pair scores.
  The report also records hashes, network calls, actual visits and faults.
  Keep `games.txt` and `openings.txt` with the report. An incomplete run
  without a report cannot establish a result.

### Save search targets during a teacher match

Add `--record-targets 1001` to any teacher command above. Choose a fresh
range of IDs for each run. Game `1001 + 2 * i` has the teacher playing
black for opening `i` (starting at zero). The next ID has the teacher
playing white. Forfeits keep their IDs in the log but contribute no targets.

The worker copies each search after that turn's clock stops and writes
the two games in opening order after play. The parent checks the game log,
the complete legal move lists, chosen actions, visit totals and results.
The separate `targets.bin` archive uses the Ataxx CPAX02 encoding. Opening
moves have no labels. Both players' subsequent turns include their original
visits, root value, proof and recommendation. Fixed searches retain the
requested visit budget. Timed searches store the actual number of visits
as the replay budget. The original time limit remains in `report.json`.

Read the archive with `training.ataxx.turns`. Keep the `targets` section
of the report, both model digests, openings and game log with it. A deadline
may leave the selected action unvisited. Such games go to individual
`unvisited-ID.raw` files for inspection, outside the archive. Ignore partial
runs without a final report. Capture is opt-in and produces no training
manifest. Before using any labels, separate the players by seat and keep
all games from those openings out of independent strength tests.
