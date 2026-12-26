"""Independent replay of the v2 generator's random stream and sampling contract."""

from games.amazons.verify import initial_board
from games.ataxx.verify import Board

from .records import legal_ids
from .targets import Proof

MASK = 2**64 - 1


class Schedule:
    def __init__(self, first, info):
        self.info = info
        self.amazons = info["game"] == "amazons"
        seed = (first.game * 0x9E3779B97F4A7C15) & MASK
        self.state = ((seed << 31) | (seed >> 33)) & MASK
        self.opening = self.draw(8)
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
            src, dst = divmod(moves[self.draw(len(moves))], 64)
            us ^= (1 << src) | (1 << dst)
            shots = sorted(legal_ids(us, us | them | walls, dst))
            walls |= 1 << (shots[self.draw(len(shots))] % 64)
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
        if self.amazons:
            # Both Amazons teachers consume one seed per searched decision.
            self.draw(1)
            if self.info["search"] == "uct" and target.proof != Proof.UNKNOWN:
                raise ValueError("UCT cannot supply a proof")
        elif target.proof != Proof.UNKNOWN:
            if row.played != target.best_action:
                raise ValueError("Ataxx ignored a proof")
            return
        if self.select(turn, target) != row.played:
            raise ValueError("Played action disagrees with the sampling schedule")

    def select(self, turn, target):
        # In Amazons a forced win still consumes the same random draws.
        weights = target.policy_counts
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
