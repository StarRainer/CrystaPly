# Local matches

## Run a quick Amazons pair

Build with `cargo build --workspace --release --locked`. Use only trusted
executables. They run with your account's permissions. In a fresh shell,
run one example below. Both players use the same binary and a short time
budget to check the connection. Choose a new output directory on each run.

**PowerShell**

```powershell
$bot = '.\target\release\crystaply-botzone.exe'
$arena = '.\target\release\crystaply-arena.exe'
$oldBudget = $env:CRYSTAPLY_TIME_MS
try {
    $env:CRYSTAPLY_TIME_MS = '20'
    & $arena $bot $bot artifacts/check --seed 43
    & $arena --report artifacts/check
} finally {
    $env:CRYSTAPLY_TIME_MS = $oldBudget
}
```

**Bash**

```sh
bot=target/release/crystaply-botzone
CRYSTAPLY_TIME_MS=20 target/release/crystaply-arena "$bot" "$bot" artifacts/check --seed 43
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
CRYSTAPLY_KEEP_RUNNING=1 CRYSTAPLY_TIME_MS=20 target/release/crystaply-arena \
  "$bot" "$bot" artifacts/keep --keep-a --keep-b --seed 43
target/release/crystaply-arena --report artifacts/keep
```

The default is the [single-request protocol](botzone.md). Use `--keep-a`
or `--keep-b` for persistent processes. The first request includes the full
history, including both players' prescribed opening turns. Later requests
contain only the opponent's last turn. Persistent players must flush a move
line and the `>>>BOTZONE_REQUEST_KEEP_RUNNING<<<` marker on a separate line.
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

## Alpha-beta benchmarks

Use the same release binary and machine for repeated measurements. This
example prints CSV for four deterministic positions after 0, 10, 20 and 30
turns. Use fixed depth to check scores and work, fixed nodes to measure
throughput and fixed time to compare completed depth. An interrupted first
iteration leaves the score blank. Compare playing strength in paired matches.

```sh
cargo run --release --locked -p crystaply-amazons --example search_bench -- depth 2
cargo run --release --locked -p crystaply-amazons --example search_bench -- nodes 200000
cargo run --release --locked -p crystaply-amazons --example search_bench -- ms 900
```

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
For example, after building the workspace with the release profile:

```sh
bot=target/release/crystaply-ataxx-bot
python -S -m arena.duel ataxx "$bot" "$bot" artifacts/paired-check \
  --model checkpoints/first/best.bin --seed 451 --pairs 2 \
  --time-ms 10 --timeout-ms 500 --reuse-b
```

The second player is the candidate. Each pair shares a seeded opening and
swaps colors in randomized order. The referee samples legal actions
uniformly for up to four opening plies. For Amazons it samples a queen move
then an arrow. For local compatibility tests, select `--single-a`,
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
