# Botzone Simple I/O

The [local adapter](../botzone/src/main.rs) defaults to one request per process
for [Botzone Amazons](https://wiki.botzone.org.cn/index.php?title=Amazons).
It reads the declared history and writes six space-separated coordinates.
The executable makes no network requests.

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
@('1', '-1 -1 -1 -1 -1 -1') | cargo run --quiet --locked -p crystaply-botzone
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

For a storage-backed submission, set `BOTZONE_KEEP_RUNNING` in the generated
source to match the Bot's keep-running setting. The default is `false`.
Check the marker and a second response with stdin still open before deploying
a persistent build. The storage-backed player ignores local environment options.

## Search

The binary checks terminal positions before static evaluation
and uses iterative deepening with a default budget of 900 milliseconds.
Set `CRYSTAPLY_TIME_MS=0` for the deterministic first legal turn. The CI
workflow also runs full paired games between a packed binary and the release
adapter with a short nonzero budget. No upload or account access is involved.

The default is `CRYSTAPLY_SEARCH=alpha-beta`. Set `CRYSTAPLY_SEARCH=uct` to
try action-level tree search. Both return one complete turn. For local match
commands, the arena passes environment variables through to both executables.
The UCT player allocates up to 64 MiB for edges and rebuilds the tree for each
request.
