"""Search evidence and default labels, always from the root player's perspective."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
import struct

# Shared with training/targets.rs. Action IDs use the game's policy encoding.
SEARCH = struct.Struct("<fIbH")


GUMBEL_MASS = 1 << 24


def pruned_counts(visits, label):
    """Rust keeps the last tied visit leader and only reduces other counts."""
    lead = max(range(len(visits)), key=lambda i: (visits[i], i))
    return label[lead] == visits[lead] and all(
        0 <= p <= n for p, n in zip(label, visits, strict=True)
    )


def read_policy(raw, offset, count):
    end = offset + 4 * count
    if end > len(raw):
        raise ValueError("Truncated policy target")
    return struct.unpack_from(f"<{count}I", raw, offset), end


class Proof(IntEnum):
    LOSS = -1
    DRAW = 0
    WIN = 1
    UNKNOWN = 2


@dataclass(frozen=True, slots=True)
class Target:
    """The root search and the associated self-play decision before normalization."""

    actions: tuple[int, ...]
    policy_counts: tuple[int, ...]
    outcome: float
    played_action: int
    root_value: float
    visits: tuple[int, ...]
    budget: int
    proof: Proof
    best_action: int

    @property
    def action_count(self):
        return len(self.actions)

    def check_after(self, previous, *, same_player):
        """Compare adjacent proofs only. An unresolved decision breaks the chain."""
        if Proof.UNKNOWN in (previous.proof, self.proof):
            return
        # A proven win or draw follows the proven choice. In a proven loss
        # every legal choice loses, even if the sampler picked another move.
        expected = previous.proof if same_player else -previous.proof
        if self.proof != expected:
            raise ValueError("Inconsistent proofs for consecutive decisions")

    def check_terminal(self, *, require_win_proof):
        """Only the decision that ended play can be checked against the result."""
        if self.proof == Proof.UNKNOWN:
            # PUCT proves a win as soon as it visits a winning terminal child.
            # A terminal loss or draw can leave other choices unresolved.
            if require_win_proof and self.outcome == 1:
                raise ValueError("Missing proof for a terminal win")
        elif self.proof != 2 * self.outcome - 1:
            raise ValueError("Search proof contradicts the terminal result")

    @classmethod
    def from_search(cls, actions, visits, outcome, played, metadata, label=None):
        """Rebuild the original supervision without changing the search record."""
        value, budget, _, best = metadata
        proof, policy = search_policy(actions, visits, metadata)
        if label is not None:
            if proof != Proof.UNKNOWN:
                if label != visits:
                    raise ValueError("A proven root must retain its search evidence")
            elif len(label) != len(visits) or (
                sum(label) != GUMBEL_MASS and not pruned_counts(visits, label)
            ):
                raise ValueError("Invalid policy target")
            else:
                policy = label
        if played not in actions or not visits[actions.index(played)]:
            raise ValueError("Invalid played action")
        if proof in (Proof.WIN, Proof.DRAW) and played != best:
            raise ValueError("Played action disagrees with the proven choice")
        return cls(actions, policy, outcome, played, value, visits, budget, proof, best)


@dataclass(frozen=True, slots=True)
class PackedTarget:
    """A view into a validated record, including the search header."""

    evidence: memoryview
    outcome: float
    proof: Proof
    played_action: int
    action_count: int
    decode_entries: Callable
    extended: bool = False

    def unpack(self):
        metadata = SEARCH.unpack_from(self.evidence)
        offset = SEARCH.size
        label = None
        if self.extended:
            label, offset = read_policy(self.evidence, offset, self.action_count)
        actions, visits = self.decode_entries(self.evidence[offset:])
        return Target.from_search(
            actions, visits, self.outcome, self.played_action, metadata, label
        )


def search_policy(actions, visits, metadata):
    """Validate one search independently of the action in the original game."""
    value, budget, code, best = metadata
    proof = Proof(code)
    if not -1 <= value <= 1 or (proof != Proof.UNKNOWN and value != proof):
        raise ValueError("Invalid root value or inconsistent proof")
    if len(actions) != len(visits) or not 0 < sum(visits) <= budget:
        raise ValueError("Invalid simulation count or budget")
    if proof in (Proof.DRAW, Proof.LOSS) and 0 in visits:
        raise ValueError("Draw or loss proof has an unvisited action")
    if best not in actions:
        raise ValueError("Invalid search recommendation")
    if proof in (Proof.WIN, Proof.DRAW):
        if not visits[actions.index(best)]:
            raise ValueError("Unvisited proven recommendation")
        return proof, tuple(int(action == best) for action in actions)
    return proof, visits


def policy_weights(counts):
    """Normalize padded rows after applying proof corrections."""
    return (counts / counts.sum(axis=1, keepdims=True)).astype("float16")
