"""Standard-library Ataxx replay rules shared by dataset and Botzone checks."""

import re

FIRST = "-1 -1 -1 -1"
SIDE = 7
FULL = (1 << 49) - 1
OFFSETS = [
    (dx, dy) for dy in range(-2, 3) for dx in range(-2, 3) if max(abs(dx), abs(dy)) == 2
]


def ring(square, distance):
    x, y = square % SIDE, square // SIDE
    return sum(
        1 << t
        for t in range(49)
        if max(abs(x - t % SIDE), abs(y - t // SIDE)) == distance
    )


NEAR = [ring(i, 1) for i in range(49)]
FAR = [ring(i, 2) for i in range(49)]


def squares(bits):
    while bits:
        yield (bits & -bits).bit_length() - 1
        bits &= bits - 1


def reach(bits, masks):
    result = 0
    for i in squares(bits):
        result |= masks[i]
    return result


def features(us, them):
    empty = FULL ^ (us | them)
    return (
        us,
        them,
        empty,
        reach(us, NEAR) & empty,
        reach(them, NEAR) & empty,
        reach(us, FAR) & empty,
        reach(them, FAR) & empty,
        FULL,
    )


def index(src, dst):
    if src is None:
        return dst
    delta = src % SIDE - dst % SIDE, src // SIDE - dst // SIDE
    return (1 + OFFSETS.index(delta)) * 49 + dst


JUMPS = [{dst: index(src, dst) for dst in squares(FAR[src])} for src in range(49)]


def legal(planes, forbidden, white):
    us, them, empty, clones = planes[:4]
    moves = {dst: (None, dst) for dst in squares(clones)}
    for src in squares(us):
        for dst in squares(FAR[src] & empty):
            if forbidden:
                placed = us ^ (1 << src) ^ (1 << dst)
                if ((them, placed) if white else (placed, them)) in forbidden:
                    continue
            moves[JUMPS[src][dst]] = (src, dst)
    return moves


def terminal(planes, ply):
    """Score in {0,1,2} from the current player's perspective, or None."""
    us, them, empty, clones, other, jumps, theirs, _ = planes
    mobile, opponent = bool(clones | jumps), bool(other | theirs)
    if mobile and opponent and ply < 401:
        return None
    diff = us.bit_count() - them.bit_count()
    diff += (int(mobile) - int(opponent)) * empty.bit_count()
    return 1 + (diff > 0) - (diff < 0)


class Board:
    """Track pre-conversion transitions separately from the current stones."""

    def __init__(self):
        self.ply = 0
        self.history = {}
        self.snapshot = (1 | (1 << 48), (1 << 6) | (1 << 42))
        self._update(*self.snapshot)

    def _update(self, us, them):
        self.planes = features(us, them)
        self.outcome = terminal(self.planes, self.ply)
        self.moves = {}
        if self.outcome is None:
            self.moves = legal(self.planes, self.history.get(self.snapshot), self.ply % 2)
            if not self.moves:
                self.outcome = 0

    def advance(self, action):
        src, dst = self.moves[action]
        us, them = self.planes[:2]
        placed = (us | (1 << dst)) ^ (0 if src is None else 1 << src)
        new = (them, placed) if self.ply % 2 else (placed, them)
        self.history.setdefault(self.snapshot, set()).add(new)
        self.snapshot = new
        flips = NEAR[dst] & them
        self.ply += 1
        self._update(them ^ flips, placed | flips)


def initial_board():
    return Board()


def finished(board):
    return board.outcome is not None


def play_move(board, seat, line):
    if seat != board.ply % 2 or not re.fullmatch(r"[0-6](?:[ \t]+[0-6]){3}", line.strip()):
        return False
    x, y, u, v = map(int, line.split())
    src, dst = x + SIDE * y, u + SIDE * v
    # A clone's policy index omits its source. Check that stone before canonicalizing.
    if not (board.planes[0] & (1 << src)):
        return False
    action = dst if NEAR[src] & (1 << dst) else JUMPS[src].get(dst)
    if action not in board.moves:
        return False
    board.advance(action)
    return True
