# Architecture

CrystaPly separates game decisions from platform messages. The Cargo workspace
has five packages and uses only the Rust standard library.

| Package | Responsibility | Depends on |
| --- | --- | --- |
| [crystaply-engine](../engine/src/lib.rs) | Game interfaces, search and residual inference | — |
| [crystaply-amazons](../games/amazons/src/lib.rs) | Board, turns, input planes and neural inference | engine |
| [crystaply-ataxx](../games/ataxx/src/lib.rs) | Ataxx rules, history, policy indices and neural evaluation | engine |
| [crystaply-botzone](../botzone/src/protocol.rs) | Player settings, history, per-turn clocks and process I/O | engine, amazons, ataxx |
| [crystaply-arena](arena.md) | Launch local players and validate paired games | engine, amazons |

## How a game becomes a model

1. [Generate games](../training/generate.py) with an exported network.
   Each game supplies its rules, action encoding and record size bounds.
   The shared [self-play loop](../training/selfplay.rs) runs search and sampling.
2. [Replay the records](../training/annotations.py) against independent
   Python rules. The [shard reader](../training/shards.py) checks that a
   manifest names the correct game, model digest and search format. A
   sampled queen move and its shot are two decisions for the same player.
3. [Train](../training/fit.py) the [network](../training/model.py) on the
   search policy and outcome. Export `best.bin` and check its predictions
   against PyTorch before using it for another generation or a match.
4. [Evaluate the candidate](arena.md) on paired openings, swapping sides.
   Keep evaluation openings separate from training data.

## Follow one Amazons turn

1. The [adapter](../botzone/src/main.rs) reads the full history at startup.
   A persistent process then accepts one opponent turn per request.
2. [`Turn`](../games/amazons/src/turn.rs) parses the coordinates, and
   `Board::play` checks the move and shot. The arena uses the same checks
   for live replies and recorded games.
3. PUCT uses the network's policy and value to search both decisions.
   `Turn::try_from` requires the resulting path to contain a move and a shot.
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

## Evaluation and proofs

For each unresolved leaf the game maps the network output to legal action
logits and a value for the side to move. Training starts with a
[randomly initialized network](training.md#build-a-small-training-run).
Competitive play and self-play use the same model loader.

At a terminal node the rules determine the outcome. The Amazons board can
also prove some separated endgames by constructing a legal sequence that
outlasts the opponent's maximum remaining turns. An unsuccessful proof
leaves the position unresolved. Reaching the tree capacity stops expansion
without inventing a value or counting the unfinished simulation.

## Extending the workspace

Start with a package under `games/` and register it in the root workspace.
Both games have two players. Implement `TreePosition::no_moves` for a
game that scores the final board when legal actions run out.

| Goal | Interface | Contract to test |
| --- | --- | --- |
| Validate actions | [`Game`](../engine/src/game.rs) | Illegal actions return `None`. Only the game decides when control changes. |
| Search with a model | [`TreePosition`](../engine/src/tree.rs) extends `Game` | The value is for the player to move, including intermediate phases. Terminal scores and proofs agree with the rules. |
| Evaluate leaves | [Neural inference](../engine/src/neural.rs) | Project the policy onto legal actions in generator order. Check logits and value against PyTorch. |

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

The [PUCT search](../engine/src/policy.rs) accepts a function that scores legal
actions and estimates the position for the player to move. Each node stores
its own player's value. Selection and backup convert child values to the
parent's perspective. One proven winning action solves a node as a win. A
loss requires every legal action to lose. A draw requires every action to be
resolved and the best one to draw. At the time limit, a proven win
takes priority over a more frequently visited, unresolved action.

During self-play, [Gumbel search](../engine/src/policy/gumbel.rs) can
sample candidates without replacement and eliminate them in rounds.
Both searches share leaf evaluation and proofs. The same numeric checks
apply to local predictions and external replies. A faulty local evaluator
stops the search. An invalid external reply leaves the request pending.

The [Python sampler](../training/sampling.py) independently reproduces
the generator's random draws to verify recorded budgets and moves.
Amazons consumes a draw for each searched decision, even on a proven
line. Ataxx plays a proven recommendation directly. Keeping these streams
aligned lets old games replay with the same seeds.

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
