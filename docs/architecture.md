# Architecture

CrystaPly separates game decisions from platform messages. The Cargo workspace
has four packages and uses only the Rust standard library.

| Package | Responsibility | Depends on |
| --- | --- | --- |
| [crystaply-engine](../engine/src/game.rs) | Shared `Game` interface | — |
| [crystaply-amazons](../games/amazons/src/lib.rs) | Board, legal actions, and transitions | engine |
| [crystaply-botzone](../botzone/src/main.rs) | Parse a request, replay history, and print a turn | engine, amazons |
| [crystaply-arena](arena.md) | Launch local players and validate paired games | engine, amazons |

## Actions and turns

A game chooses its own player and action types. A position exposes
`to_move()`, `legal_actions()`, and `after(action)`. An illegal action returns
`None` and the original position stays intact.

In Amazons, a queen move leaves the moving player in control. The board remembers
which queen must shoot. The shot places an arrow and passes control to the
opponent. A future search must check the player at both ends of an edge before
changing the perspective of a value estimate.

The [board](../games/amazons/src/board.rs) stores three 64-bit masks for black
queens, white queens, and arrows. A square at `(x, y)` maps to bit `8 * y + x`.
The two phases share the [same ray generator](../games/amazons/src/movegen.rs).
A shot can land on the square the queen just vacated.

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

For a new game, add a package under `games/`, register it in the root workspace,
implement `Game`, and test its turn boundaries. Add the corresponding platform
format and a training configuration when needed. Keep game identifiers out of
the shared engine.

The arena keeps process handling separate from Amazons turn encoding.

## Search

The [search interface](../engine/src/search.rs) works on complete turns.
Each edge must pass control to the opponent, so negamax changes perspective
once per turn. A game supplies a legal turn iterator, a fast transition for
generated turns and a static score. User input always goes through validation.

Iterative deepening reuses the previous choice first. Alpha-beta bounds skip
irrelevant branches. Time, node count and depth can limit the search.
An interrupted iteration never replaces a completed result. A terminal
position has no move, even when the depth limit is zero.
