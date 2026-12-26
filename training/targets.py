"""Search evidence and default labels, always from the root player's perspective."""

from dataclasses import dataclass
from enum import IntEnum
import struct

# Shared with training/targets.rs. Action IDs use the game's policy encoding.
SEARCH = struct.Struct("<fIbH")


class Proof(IntEnum):
    LOSS = -1
    DRAW = 0
    WIN = 1
    UNKNOWN = 2


@dataclass(frozen=True, slots=True)
class Target:
    """A decision and its terminal label. Missing v1 evidence stays None.

    policy_counts are the weights before normalization. Only visits represent
    the original search, since v1 could overwrite counts with a proof.
    """

    actions: tuple[int, ...]
    policy_counts: tuple[int, ...]
    outcome: float
    played_action: int | None
    root_value: float | None
    visits: tuple[int, ...] | None = None
    budget: int | None = None
    proof: Proof | None = None
    best_action: int | None = None

    def check_after(self, previous, *, same_player):
        """Compare adjacent proofs only. An unresolved decision breaks the chain."""
        if previous.proof in (None, Proof.UNKNOWN) or self.proof in (
            None,
            Proof.UNKNOWN,
        ):
            return
        # A proven win or draw follows the proven choice. In a proven loss
        # every legal choice loses, even if the sampler picked another move.
        expected = previous.proof if same_player else -previous.proof
        if self.proof != expected:
            raise ValueError("Inconsistent proofs for consecutive decisions")

    def check_terminal(self, *, require_win_proof):
        """Only the decision that ended play can be checked against the result."""
        if self.proof is None:
            return
        if self.proof == Proof.UNKNOWN:
            # PUCT proves a win as soon as it visits a winning terminal child.
            # A terminal loss or draw can leave other choices unresolved.
            if require_win_proof and self.outcome == 1:
                raise ValueError("Missing proof for a terminal win")
        elif self.proof != 2 * self.outcome - 1:
            raise ValueError("Search proof contradicts the terminal result")

    @classmethod
    def from_search(cls, actions, visits, outcome, played, metadata):
        """Rebuild the original supervision without changing the search record."""
        value, budget, code, best = metadata
        proof = Proof(code)
        if not -1 <= value <= 1 or (proof != Proof.UNKNOWN and value != proof):
            raise ValueError("Invalid root value or inconsistent proof")
        if not 0 < sum(visits) <= budget:
            raise ValueError("Invalid simulation count or budget")
        # A win needs one solved child. A draw or loss requires all of them.
        if proof in (Proof.DRAW, Proof.LOSS) and 0 in visits:
            raise ValueError("Draw or loss proof has an unvisited action")
        if (
            best not in actions
            or played not in actions
            or not visits[actions.index(played)]
        ):
            raise ValueError("Invalid search recommendation or played action")
        if proof in (Proof.WIN, Proof.DRAW):
            if played != best:
                raise ValueError("Played action disagrees with the proven choice")
            policy = tuple(int(action == best) for action in actions)
        else:
            policy = visits
        return cls(actions, policy, outcome, played, value, visits, budget, proof, best)


def policy_weights(counts):
    """Normalize padded rows after applying proof corrections."""
    return (counts / counts.sum(axis=1, keepdims=True)).astype("float16")
