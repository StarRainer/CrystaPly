# Architecture

CrystaPly separates game decisions from platform messages. The Cargo workspace
has five packages and uses only the Rust standard library.

| Package | Responsibility | Depends on |
| --- | --- | --- |
| [crystaply-engine](../engine/src/lib.rs) | Game interfaces, search and residual inference | — |
| [crystaply-amazons](../games/amazons/src/lib.rs) | Board, turns, evaluation and neural inference | engine |
| [crystaply-ataxx](../games/ataxx/src/lib.rs) | Ataxx rules, history, policy indices and neural evaluation | engine |
| [crystaply-botzone](../botzone/src/protocol.rs) | Player settings, history, per-turn clocks and process I/O | engine, amazons, ataxx |
| [crystaply-arena](arena.md) | Launch local players and validate paired games | engine, amazons |

## Follow one Amazons turn

1. The [adapter](../botzone/src/main.rs) reads the full history at startup.
   A persistent process then accepts one opponent turn per request.
2. [`Turn`](../games/amazons/src/turn.rs) parses the coordinates, and
   `Board::play` checks the move and shot. The arena uses the same checks
   for live replies and recorded games.
3. The search returns a complete turn or a sequence of actions. For an
   action sequence, `Turn::try_from` requires a move followed by a shot.
4. The adapter applies its own turn and flushes the reply. Persistent
   sessions reuse the board and model. [Persistent PUCT](botzone.md#persistent-play)
   can also follow the actual move and reply to retain a subtree.

## Actions and turns

A game chooses its own player and action types. A position exposes
`to_move()`, `legal_actions()`, and `after(action)`. An illegal action returns
`None` and the original position stays intact.

In Amazons, a queen move leaves the moving player in control. The board remembers
which queen must shoot. The shot places an arrow and passes control to the
opponent. Search checks the player at both ends of an edge before
changing the perspective of a value estimate.

The [board](../games/amazons/src/board.rs) stores three 64-bit masks for black
queens, white queens, and arrows. A square at `(x, y)` maps to bit `8 * y + x`.
The two phases share the [same ray generator](../games/amazons/src/movegen.rs).
A shot can land on the square the queen just vacated.

In [Ataxx](ataxx.md), an action switches players immediately. Scoring depends
on the position after the move. The game keeps pre-conversion snapshots
to check repeated transitions. The shared tree accepts cloneable positions
and borrows the root for each PUCT simulation.

## Static evaluation

[Board::evaluate](../games/amazons/src/evaluation.rs) compares the sides at
the start of a complete turn. It floods open squares from both sets of queens,
once along sliding rays and once by adjacent steps. First arrivals count
toward territory. Ties are neutral. The amount of shared space controls the
contribution of immediate access and individual queen mobility. Once neither
side can reach the other's space the estimate uses exclusive area alone.
This is a heuristic. A narrow room may contain squares a queen cannot use
in a single sequence. Always check for legal turns before using the score.

## Extending the workspace

Start with a package under `games/` and register it in the root workspace.
Choose the interfaces needed for the game. All searches assume two opponents.
Alpha-beta treats a position without a legal turn as a loss. For UCT and
PUCT, implement `TreePosition::no_moves` if the game scores such a position.

| Goal | Interface | Contract to test |
| --- | --- | --- |
| Validate actions | [`Game`](../engine/src/game.rs) | Illegal actions return `None`. Only the game decides when control changes. |
| Use alpha-beta | [`Position`](../engine/src/search.rs) | Each generated turn switches players. Its fast transition agrees with checked play. |
| Use UCT or PUCT | [`TreePosition`](../engine/src/tree.rs) extends `Game` | The value is for the player to move, including intermediate phases. Terminal values and `no_moves` must agree on win, draw or loss. |

Use the [Amazons board](../games/amazons/src/board.rs) and
[opening tests](../games/amazons/tests/opening.rs) as examples. Keep game
identifiers, coordinate formats and feature planes out of the engine.
The arena and default Botzone binary select Amazons. The Ataxx binary
uses the same [protocol](../botzone/src/protocol.rs) and [runtime settings](../botzone/src/settings.rs).
Its [Turn](../games/ataxx/src/action.rs) preserves the source of a clone for
validation. Search can then treat equivalent clones as a single action.

For [standalone builds](botzone.md#build-a-submission), register the entry
file and independent game verifier in [the builder](../botzone/package.py).
The verifier supplies the first-turn sentinel, initial board, move validation
and terminal check. Ataxx also uses its [Python rules](../games/ataxx/verify.py)
to replay training records. Keep process management and restart checks in
[the shared smoke test](../botzone/smoke.py).

## Search

The [search interface](../engine/src/search.rs) works on complete turns.
Each edge must pass control to the opponent, so negamax changes perspective
once per turn. A game supplies a legal turn iterator, a fast transition for
generated turns and a static score. User input always goes through validation.

Iterative deepening reuses the previous choice first. Alpha-beta bounds skip
irrelevant branches. Time, node count and depth can limit the search.
An interrupted iteration never replaces a completed result. A terminal
position has no move, even when the depth limit is zero.

The default alpha-beta search caches positions in a fixed-size table, comparing
the complete board before using any cached result. Entries record an exact
value, lower bound or upper bound. A cutoff move at the same depth is tried
only after a legality check. Principal variation search probes alternative
moves with a narrow window and re-searches a possible improvement. The move
ordering heuristic leaves every legal turn available.

The optional [UCT search](../engine/src/tree.rs) branches on individual
actions. Each edge records rewards from the choosing player's perspective.
Backpropagation changes the sign only when control changes. Simulation
combines a cached position estimate with short random continuations.
In Amazons, a bitboard rank selects a random action without allocating the
whole list. The bot follows the most visited path until both phases finish.

The [PUCT search](../engine/src/policy.rs) accepts a function that scores legal
actions and estimates the position for the player to move. Each node stores
its own player's value. Selection and backup convert child values to the
parent's perspective. One proven winning action solves a node as a win. A
loss requires every legal action to lose. A draw requires every action to be
resolved and the best one to draw. At the time limit, a proven win
takes priority over a more frequently visited, unresolved action.

[`PolicySession`](../engine/src/policy/session.rs) checks the complete position
before promoting a subtree. The player follows two full turns. During
[self-play](training.md#self-play-reuse), a teacher follows one sampled
action, including the move before an Amazons shot. Only child visits count
towards the next budget. The optional [evaluation cache](../training/evaluation_cache.rs)
stores raw values and ordered policy logits within one game. Visit counts
and proofs belong to the search tree.

[Amazons](../games/amazons/src/neural.rs) and [Ataxx](../games/ataxx/src/neural.rs)
each define their spatial features, model signatures and policy projections.
Both use the [CPU kernels](../engine/src/neural.rs) to evaluate frozen weights
exported from [Python](training.md). The kernels clear the extra row and
column after each convolution on a 7×7 board, and global context pools only
playable squares. Both games select a compiled width once at load time.
On each square, the shared output layer computes all policy channels,
one channel, or just the value. The game selects these channels according
to its action encoding. All squares contribute to the value estimate.
Search is independent of board size and network architecture.
