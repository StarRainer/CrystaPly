"""Validate Amazons moves and the final position of a local JSON replay."""

import argparse
import json
import math
import re
from pathlib import Path


FIRST = "-1 -1 -1 -1 -1 -1"


def initial_board():
    black = {(2, 0), (5, 0), (0, 2), (7, 2)}
    return [black, {(x, 7 - y) for x, y in black}, set()]


def play_move(board, seat, line):
    if not re.fullmatch(r"[0-7](?:[ \t]+[0-7]){5}", line.strip()):
        return False
    x, y, u, v, a, b = map(int, line.split())
    occupied = set.union(*board)

    def clear(start, end):
        dx, dy = end[0] - start[0], end[1] - start[1]
        n = max(abs(dx), abs(dy))
        if not n or (dx and dy and abs(dx) != abs(dy)):
            return False
        return all(
            (start[0] + i * (dx // n), start[1] + i * (dy // n)) not in occupied
            for i in range(1, n + 1)
        )

    if (x, y) not in board[seat] or not clear((x, y), (u, v)):
        return False
    occupied.remove((x, y))
    occupied.add((u, v))
    if not clear((u, v), (a, b)):
        return False
    board[seat].remove((x, y))
    board[seat].add((u, v))
    board[2].add((a, b))
    return True


def finished(board):
    # Any empty adjacent square permits a move with an arrow back to its origin.
    occupied = set.union(*board)
    seat = len(board[2]) % 2
    return not any(
        (u, v) not in occupied and max(abs(x - u), abs(y - v)) == 1
        for x, y in board[seat]
        for u in range(8)
        for v in range(8)
    )


def legal_finish(turns, scores):
    """Replay an entire standard 8x8 game, including the terminal no-moves test."""
    if not turns:
        return False
    board = initial_board()
    for i, turn in enumerate(turns):
        response = turn["response"]
        if isinstance(response, dict):
            keys = ("x0", "y0", "x1", "y1", "x2", "y2")
            if any(type(response.get(k)) is not int for k in keys):
                return False
            response = " ".join(str(response[k]) for k in keys)
        if (
            turn["seat"] != i % 2
            or not isinstance(response, str)
            or not play_move(board, i % 2, response)
        ):
            return False
    loser = len(turns) % 2
    return scores[loser] < scores[1 - loser] and finished(board)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "replay", type=Path, help="JSON with turns and both players' scores"
    )
    args = cli.parse_args()
    try:
        replay = json.loads(args.replay.read_text(encoding="utf-8-sig"))
        scores = [player["score"] for player in replay["players"]]
        if (
            len(scores) != 2
            or not all(
                type(score) in (int, float) and math.isfinite(score) for score in scores
            )
            or not legal_finish(replay["turns"], scores)
        ):
            cli.error("Illegal moves, incomplete game or mismatched scores")
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        IndexError,
        OverflowError,
    ) as error:
        cli.error(str(error))
    print("Amazons finish verified")


if __name__ == "__main__":
    main()
