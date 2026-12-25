# Botzone Simple I/O

The [local adapter](../botzone/src/main.rs) defaults to one request per process
for [Botzone Amazons](https://wiki.botzone.org.cn/index.php?title=Amazons).
It reads the declared history and writes six space-separated coordinates.
The executable makes no network requests.

The [Ataxx binary](ataxx.md) shares the protocol loop and uses four
coordinates. It can load [Ataxx weights](ataxx.md#train-and-play) through
`CRYSTAPLY_NN_MODEL`. The examples below apply to Amazons.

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
Check the marker and a second response with stdin still open before deploying.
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
