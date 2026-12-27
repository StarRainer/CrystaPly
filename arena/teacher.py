"""Measure a frozen Ataxx teacher against a native Rust opponent."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import time

from arena.capture import archive
from arena.paired import interval
from games.ataxx.verify import Board, play_move
from training import batching


def replay(opening):
    board = Board()
    if opening != "-":
        for move in opening.split(","):
            if not play_move(board, board.ply % 2, move):
                raise ValueError("Illegal opening move")
    if board.outcome is not None:
        raise ValueError("Opening already ended")
    return board


def verify(openings, raw, visits):
    """Replay each move independently. A timeout loses even with a legal move."""
    rows = raw.decode("ascii").splitlines()
    if len(rows) != 2 * len(openings) or not openings:
        raise ValueError("Expected two games per opening")
    samples = [[], []]
    results = [[], []]
    faults = Counter()
    histories = set()
    for number, line in enumerate(rows):
        index, seat = divmod(number, 2)
        header, *moves = line.split(";")
        pair, color, result, reason = header.split()
        if (int(pair), int(color)) != (index, seat) or not moves:
            raise ValueError("Missing game or incorrect seat order")
        board = replay(openings[index])
        history = [openings[index]]
        for i, move in enumerate(moves):
            side, x, y, u, v, us, count, calls, cap = map(int, move.split())
            if (
                board.outcome is not None
                or side != (board.ply % 2) ^ seat
                or us < 0
                or count < 0
                or (visits and count > visits)
                or not 1 <= calls <= count + 1
                or cap not in (0, 1)
            ):
                raise ValueError("Invalid turn or search accounting")
            samples[side].append((us, count, calls, cap))
            action = f"{x} {y} {u} {v}"
            if not visits and us >= 1_000_000:
                fault = "timeout"
            elif not play_move(board, board.ply % 2, action):
                fault = "illegal"
            else:
                history.append(action)
                continue
            if i + 1 != len(moves) or fault != reason or int(result) != 2 * side - 1:
                raise ValueError("Incorrect forfeit")
            faults[("opponent" if side else "teacher") + "_" + fault] += 1
            break
        else:
            if board.outcome is None or reason != "normal":
                raise ValueError("Incomplete game")
            score = (board.outcome - 1) * (-1 if (board.ply % 2) ^ seat else 1)
            if score != int(result):
                raise ValueError("Mismatched game result")
            histories.add(tuple(history))
        results[seat].append(int(result))

    def stats(turns):
        if not turns:
            return {"turns": 0, "evaluations": 0}
        times, counts, calls, caps = zip(*turns)
        return dict(
            turns=len(turns),
            evaluations=sum(calls),
            mean_calls=mean(calls),
            mean_visits=mean(counts),
            mean_us=mean(times),
            max_us=max(times),
            capacity_limited=sum(caps),
        )

    def wdl(scores):
        return [scores.count(i) for i in (1, 0, -1)]

    black, white = results
    wins = [(int(b == 1) + int(w == 1)) / 2 for b, w in zip(black, white)]
    return dict(
        pairs=len(wins),
        wdl=wdl(black + white),
        black=wdl(black),
        white=wdl(white),
        win_rate=mean(wins),
        paired_95=interval(wins, 11140) if len(set(wins)) > 1 else None,
        double_wins=wins.count(1),
        double_losses=sum(b == w == -1 for b, w in zip(black, white)),
        faults=dict(faults),
        distinct_complete_histories=len(histories),
        teacher=stats(samples[0]),
        opponent=stats(samples[1]),
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--checkpoint", type=Path, help="PyTorch best.pt")
    models.add_argument("--native", type=Path, help="local Rust weights")
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--openings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--record-targets",
        type=int,
        metavar="FIRST_ID",
        help="save both players' search labels in an isolated Ataxx archive",
    )
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--visits", type=int)
    budget.add_argument("--time-ms", type=int)
    parser.add_argument("--backend", choices=batching.REMOTE)
    parser.add_argument("--gpu-mib", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--check-inference",
        action="store_true",
        help="only for parity tests against the same network's native export",
    )
    args = parser.parse_args(argv)
    args.model = args.native or args.checkpoint
    if not 0 < args.timeout <= 86400:
        parser.error("invalid worker timeout")
    if args.native:
        if args.backend or args.check_inference or args.batch_size not in (None, 1):
            parser.error(
                "native matches run single searches without an external backend"
            )
        args.backend = "cpu"
        args.batch_size = 1
    elif not args.backend:
        args.backend = "torch-cpu"
    if args.time_ms is not None:
        if (
            not 1 <= args.time_ms < 1000
            or args.batch_size not in (None, 1)
            or args.check_inference
        ):
            parser.error(
                "timed matches need 1–999 ms, batch size 1 and no parity checks"
            )
        args.batch_size = 1
    elif not 1 <= args.visits < 2**32:
        parser.error("expected a positive simulation count below 2^32")
    elif args.batch_size is None:
        args.batch_size = 32
    if not 1 <= args.batch_size <= 32:
        parser.error("batch size must be between 1 and 32")
    args.game = "ataxx"
    args.active_roots = args.batch_size
    args.tree_mib = 512
    args.fixed_shape = True
    args.wait_us = 0
    args.profile = False

    paths = dict(
        checkpoint=args.model,
        opponent=args.opponent,
        worker=args.worker,
        openings=args.openings,
    )
    hashes = {name: digest(path) for name, path in paths.items()}
    original = args.openings.read_bytes()
    if hashlib.sha256(original).hexdigest() != hashes["openings"]:
        raise ValueError("The opening book changed before replay")
    openings = original.decode("utf8").splitlines()
    if not openings:
        raise ValueError("Empty opening book")
    if (
        args.record_targets is not None
        and not 0 <= args.record_targets <= 2** 63 - 2 * len(openings)
    ):
        parser.error("game IDs must fit in the nonnegative signed 64-bit range")
    seen = set()
    for opening in openings:
        board = replay(opening)
        key = board.planes[:2], board.ply % 2
        if key in seen:
            raise ValueError("Duplicate opening")
        seen.add(key)

    args.out.mkdir(parents=True, exist_ok=False)
    payload = ("\n".join(openings) + "\n").encode("ascii")
    (args.out / "openings.txt").write_bytes(original)
    command = [
        args.worker,
        args.model,
        args.opponent,
        args.visits or 0,
        args.time_ms or 0,
    ]
    if args.record_targets is not None:
        command.extend(["--record-targets", args.out / "search.part"])
    if args.native:
        started = time.perf_counter()
        raw = subprocess.check_output(
            [*map(str, command), "--native"],
            input=payload,
            timeout=args.timeout * len(openings),
        )
        report = dict(total_seconds=time.perf_counter() - started)
    else:
        raw, report = batching.remote(
            args,
            hashes["checkpoint"],
            command,
            payload,
            opponent=dict(path=str(args.opponent), sha256=hashes["opponent"]),
        )
    (args.out / "games.txt").write_bytes(raw)
    if hashes != {name: digest(path) for name, path in paths.items()}:
        raise ValueError("A match input changed")
    result = verify(openings, raw, args.visits)
    if not args.native:
        batching.check_external(report, result["teacher"]["turns"], args)
        if result["teacher"]["evaluations"] != report["scheduler"]["evaluations"]:
            raise ValueError("Teacher evaluation count disagrees with the search log")
    if args.record_targets is not None:
        report["targets"] = archive(
            args.out, args.record_targets, openings, raw, args.visits
        )
    report.update(
        result=result,
        sha256=hashes,
        backend=args.backend,
        visits=args.visits,
        time_ms=args.time_ms,
        batch_size=args.batch_size,
        check_inference=args.check_inference,
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
