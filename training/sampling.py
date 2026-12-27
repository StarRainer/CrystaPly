"""Independent replay of the generator's random stream and sampling contract."""

from games.amazons.verify import initial_board
from games.ataxx.verify import Board

from .records import legal_ids
from .targets import GUMBEL_MASS, Proof, pruned_counts

MASK = 2**64 - 1


def full_search_mask(path, game, shard):
    """Select by the requested cap, even when a proof ended the search early."""
    import numpy as np
    from .annotations import decisions
    from .generate import manifest

    info = manifest(path, game)
    if not info.get("deepen") or info["deepen"][2] <= 1:
        raise ValueError(
            "Full-search selection requires --deepen with a multiplier above one"
        )
    keep = np.zeros(len(shard["games"]), dtype=bool)
    index = 0
    current = None
    for row in decisions(path, game, dataset_id=info["dataset_id"], ordered=True):
        if current != row.game:
            schedule = Schedule(row, info)
            current = row.game
        schedule.check(row)
        if row.target is None:
            continue
        target = row.target
        if (
            index >= len(keep)
            or shard["games"][index] != row.game
            or not np.array_equal(
                shard["ids"][index, : target.action_count], target.actions
            )
        ):
            raise ValueError("Training cache differs from search history")
        base = max(1, info["visits"] // 2) if row.phase else info["visits"]
        keep[index] = target.budget > base
        index += 1
    if index != len(keep):
        raise ValueError("Training cache row count differs from search history")
    return keep


class Schedule:
    def __init__(self, first, info):
        self.info = info
        self.amazons = info["game"] == "amazons"
        seed = (first.game * 0x9E3779B97F4A7C15) & MASK
        self.state = ((seed << 31) | (seed >> 33)) & MASK
        self.opening = self.draw(8)
        self.opening_actions = []
        if self.amazons:
            if self.amazons_opening() != first.opening:
                raise ValueError("Amazons opening does not match the seed")
        else:
            self.board = Board()

    def draw(self, total):
        self.state = (6364136223846793005 * self.state + 1442695040888963407) & MASK
        return (self.state * total) >> 64

    def amazons_opening(self):
        us, them, walls = (
            sum(1 << (8 * y + x) for x, y in group) for group in initial_board()
        )
        for _ in range(self.opening):
            moves = sorted(legal_ids(us, us | them | walls, 64))
            if not moves:
                raise ValueError("Unexpected terminal opening")
            move = moves[self.draw(len(moves))]
            self.opening_actions.append(move)
            src, dst = divmod(move, 64)
            us ^= (1 << src) | (1 << dst)
            shots = sorted(legal_ids(us, us | them | walls, dst))
            shot = shots[self.draw(len(shots))]
            self.opening_actions.append(shot)
            walls |= 1 << (shot % 64)
            us, them = them, us
        return us, them, walls

    def check(self, row):
        turn = row.index // 2 if self.amazons else row.index
        target = row.target
        if turn < self.opening:
            if self.amazons:
                raise ValueError("Invalid Amazons opening length")
            moves = tuple(self.board.moves)
            if target or moves[self.draw(len(moves))] != row.played:
                raise ValueError("Invalid random opening")
            self.board.advance(row.played)
            self.opening_actions.append(row.played)
            return
        if target is None:
            raise ValueError("Missing search after random opening")
        budget = self.info["visits"]
        if row.phase:
            budget = max(1, budget // 2)
        deepen = self.info["deepen"]
        if deepen and turn < deepen[0] and self.draw(deepen[1]) == 0:
            budget *= deepen[2]
        if target.budget != budget:
            raise ValueError("Unexpected self-play search budget")
        if target.proof == Proof.UNKNOWN and self.info.get("forced_playouts"):
            if not pruned_counts(target.visits, target.policy_counts):
                raise ValueError("Invalid pruned policy counts")
        if self.amazons:
            # Both Amazons teachers consume one seed per searched decision.
            self.draw(1)
            if self.info["search"] == "uct" and target.proof != Proof.UNKNOWN:
                raise ValueError("UCT cannot supply a proof")
        elif target.proof != Proof.UNKNOWN:
            if row.played != target.best_action:
                raise ValueError("Ataxx ignored a proof")
            return
        if self.info["search"] == "gumbel":
            if (
                target.proof == Proof.UNKNOWN
                and sum(target.policy_counts) != GUMBEL_MASS
            ):
                raise ValueError("Invalid Gumbel policy mass")
            if row.played != target.best_action:
                raise ValueError("Gumbel must play the selected candidate")
            return
        if self.select(turn, target) != row.played:
            raise ValueError("Played action disagrees with the sampling schedule")

    def select(self, turn, target):
        # In Amazons a forced win still consumes the same random draws.
        weights = target.policy_counts if target.proof == Proof.WIN else target.visits
        if schedule := self.info.get("temperature"):
            at, early, late = schedule
            tau = early if turn < at else late
            if tau != 1:
                draw = self.draw(1 << 53) / (1 << 53)
                best = max(range(len(weights)), key=lambda i: (weights[i], i))
                if tau:
                    # Match Rust's left-to-right f64 sum even on Python 3.12+.
                    scaled = [(n / weights[best]) ** (1 / tau) for n in weights]
                    total = 0.0
                    for w in scaled:
                        total += w
                    rank = draw * total
                    for action, w in zip(target.actions, scaled, strict=True):
                        rank -= w
                        if rank < 0:
                            return action
                return target.actions[best]
        sharpen = self.info["sharpen"]
        if sharpen and turn >= sharpen[0] and self.draw(sharpen[1]):
            return target.actions[
                max(range(len(weights)), key=lambda i: (weights[i], i))
            ]
        rank = self.draw(sum(weights))
        for action, n in zip(target.actions, weights, strict=True):
            if rank < n:
                return action
            rank -= n
        raise ValueError("Invalid sampling distribution")
