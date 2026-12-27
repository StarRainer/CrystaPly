"""Paired, independently judged matches for trusted local CrystaPly binaries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from random import Random
import subprocess
import time

from games.amazons import verify as amazons
from games.ataxx import verify as ataxx
from training.model_format import validate_weights
from training.records import legal_ids

from .evidence import inspect_sessions, valid_line
from .paired import Evidence, score_pair, summarize
from .referee import Player, clock

RULES = {"ataxx": ataxx, "amazons": amazons}


def opening(game, plies, seed):
    """Draw a playable prefix, keeping the same random stream on a retry."""
    rng = Random(seed)
    for _ in range(32):
        moves = _draw_opening(game, plies, rng)
        if moves is not None:
            return moves
    raise ValueError("Could not draw a nonterminal opening")


def _draw_opening(game, plies, rng):
    """Uniform legal actions, with separate queen and arrow draws in Amazons."""
    rules = RULES[game]
    board = rules.initial_board()
    moves = []
    for i in range(plies):
        seat = i % 2
        if game == "ataxx":
            src, dst = rng.choice(list(board.moves.values()))
            if src is None:
                src = next(ataxx.squares(board.planes[0] & ataxx.NEAR[dst]))
            points = [src, dst]
            side = 7
        else:
            masks = [sum(1 << (8 * y + x) for x, y in group) for group in board]
            us = masks[seat]
            occupied = masks[0] | masks[1] | masks[2]
            src, dst = divmod(rng.choice(sorted(legal_ids(us, occupied, 64))), 64)
            shift = (1 << src) | (1 << dst)
            arrow = (
                rng.choice(sorted(legal_ids(us ^ shift, occupied ^ shift, dst))) % 64
            )
            points = [src, dst, arrow]
            side = 8
        line = " ".join(f"{p % side} {p // side}" for p in points)
        if not rules.play_move(board, seat, line):
            raise ValueError("Illegal opening move")
        if rules.finished(board):
            return None
        moves.append(line)
    return moves


def request(rules, history, restart):
    if not restart:
        return history[-1] + "\n"
    count = len(history) // 2 + 1
    prefix = [rules.FIRST] if len(history) % 2 == 0 else []
    return "\n".join([str(count), *prefix, *history]) + "\n"


def winner(game, board, seat):
    if not RULES[game].finished(board):
        raise ValueError("Incomplete game")
    if game == "amazons":
        return 1 - seat
    return [1 - seat, None, seat][board.outcome]


def play(game, players, moves, index, candidate, timeout_ms, restart=0):
    rules = RULES[game]
    board = rules.initial_board()
    history = list(moves)
    for i, line in enumerate(history):
        if not rules.play_move(board, i % 2, line) or rules.finished(board):
            raise ValueError("Invalid initial history")
    active = {}
    exits = []
    sessions = {}
    serial = 0
    calls = []
    faults = []

    def close(seat):
        nonlocal error
        player = active.pop(seat)
        session = sessions.pop(seat)
        try:
            status = player.close()
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            # Collect the other seat and preserve the failed exchange too.
            error = f"Could not supervise seat {seat}: {type(exc).__name__}"
            status = dict(
                seat=seat, code=None, requests=len(player.calls), fault=player.fault
            )
            for call in player.calls:
                if isinstance(call["raw"], bytearray):
                    call["raw"] = call["raw"].hex()
        exits.append(status | dict(session=session))
        if player.fault:
            faults.append(player.fault)

    error = None
    try:
        while not rules.finished(board):
            if error or any(p.fault for p in active.values()):
                break
            ply = len(history)
            seat = ply % 2
            restart_now = (
                restart and ply > len(moves) and (ply - len(moves)) % restart == 0
            )
            if restart_now:
                for s in list(active):
                    close(s)
                if error or faults:
                    break
            new = seat not in active
            if new:
                command, env, keep = players[int(seat == candidate)]
                serial += 1
                sessions[seat] = serial
                active[seat] = Player(command, env, seat, keep)
            player = active[seat]
            before = len(player.calls)
            try:
                line = player.request(request(rules, history, new), timeout_ms)
            except RuntimeError as e:
                error = str(e)
                line = None
            if len(player.calls) > before:
                call = player.calls[-1]
                call.update(
                    session=sessions[seat],
                    ply=ply,
                    fresh=new,
                    persistent=player.persistent,
                )
                calls.append(call)
            if line is None:
                break
            if not valid_line(line) or not rules.play_move(board, seat, line):
                faults.append(dict(seat=seat, reason="illegal", at=clock()))
                break
            call["accepted"] = True
            history.append(line)
            if not player.persistent:
                close(seat)
                if faults:
                    break
    finally:
        for s in list(active):
            close(s)
    fault = min(faults, key=lambda f: f["at"], default=None)
    if len({f["seat"] for f in faults}) > 1:
        error = "Both players failed, cannot adjudicate"
    result = (
        None
        if error
        else (1 - fault["seat"] if fault else winner(game, board, len(history) % 2))
    )
    return dict(
        judge_error=error,
        index=index,
        candidate=candidate,
        game=game,
        opening=moves,
        history=history,
        winner=result,
        fault=fault,
        calls=calls,
        exits=exits,
    )


def audit(game, plan=None):
    """Replay saved responses from scratch, checking requests, deadlines and result."""
    if game.get("judge_error"):
        raise ValueError(game["judge_error"])
    if plan:
        i = game["index"]
        if (
            not 0 <= i < plan["pairs"]
            or game["game"] != plan["game"]
            or game["opening"] != opening(plan["game"], plan["plies"], plan["seeds"][i])
        ):
            raise ValueError("Game not drawn from registered opening plan")
    inspect_sessions(game, plan)
    rules = RULES[game["game"]]
    board = rules.initial_board()
    history = list(game["opening"])
    fault = game["fault"]
    for i, line in enumerate(history):
        if not rules.play_move(board, i % 2, line):
            raise ValueError("Illegal opening")
    verified = None
    for j, call in enumerate(game["calls"]):
        if j + 1 < len(game["calls"]) and not call.get("accepted"):
            raise ValueError("Play continued after rejection")
        seat = len(history) % 2
        if (
            call["seat"] != seat
            or call["ply"] != len(history)
            or call["request"] != request(rules, history, call["fresh"])
        ):
            raise ValueError("Request disagrees with game history")
        if "ended" not in call:
            if not fault:
                raise ValueError("Missing response evidence")
            break
        if not call["started"] <= call["ended"] <= call["deadline"]:
            raise ValueError("Unaccounted deadline violation")
        raw = bytes.fromhex(call["raw"])
        try:
            move = raw.split(b"\n", 1)[0].removesuffix(b"\r").decode("ascii")
        except UnicodeError:
            if fault and fault["reason"] == "encoding" and fault["seat"] == seat:
                verified = "encoding"
                break
            raise
        if not valid_line(move) or not rules.play_move(board, seat, move):
            if fault and fault["seat"] == seat and fault["reason"] == "illegal":
                verified = "illegal"
                break
            raise ValueError("Unexpected illegal response")
        if not call.get("accepted"):
            if fault:
                break
            raise ValueError("Missing accepted move")
        history.append(move)
    if (
        fault
        and fault["reason"] in ("illegal", "encoding")
        and verified != fault["reason"]
    ):
        raise ValueError("Unsubstantiated response fault")
    if history != game["history"]:
        raise ValueError("Missing or extra moves")
    result = (
        1 - fault["seat"] if fault else winner(game["game"], board, len(history) % 2)
    )
    if result != game["winner"]:
        raise ValueError("Mismatched winner")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_digest(path, game):
    """Reject bad shared weights before either player can forfeit a game."""
    data = path.read_bytes()
    validate_weights(data, game, local=True)
    return hashlib.sha256(data).hexdigest()


def checked_pairs(folder, plan, hashes):
    """Only the ordered, complete on-disk series may support a report."""
    if set(p.name for p in folder.glob("[0-9]*.json")) != set(hashes):
        raise ValueError("Missing or unexpected game file")
    if len(hashes) % 2:
        raise ValueError("Unpaired game file")
    for index in range(len(hashes) // 2):
        games = []
        for slot, seat in enumerate(plan["order"][index]):
            filename = f"{index:05}-{slot}.json"
            raw = (folder / filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[filename]:
                raise ValueError("Game evidence changed during play")
            record = json.loads(raw)
            if record["index"] != index or record["candidate"] != seat:
                raise ValueError("Unexpected pair or seat order")
            audit(record, plan)
            games.append(record)
        yield games


def run(args):
    if (
        min(args.pairs, args.timeout_ms, args.time_ms) <= 0
        or not 0 <= args.plies <= 4
        or args.restart < 0
    ):
        raise ValueError("Expected positive limits and 0 to 4 opening plies")
    if args.superiority and not args.confirm:
        raise ValueError("--superiority needs --confirm")
    if args.confirm and (
        args.plies < 2 or args.restart or args.single_a or args.single_b
    ):
        raise ValueError(
            "Confirmation requires randomized openings and persistent players without restarts"
        )
    rng = Random(args.seed)
    order = [rng.sample([0, 1], 2) for _ in range(args.pairs)]
    seeds = [rng.getrandbits(64) for _ in order]
    binaries = [args.baseline.resolve(strict=True), args.candidate.resolve(strict=True)]
    model = args.model.resolve(strict=True)
    model_id = model_digest(model, args.game)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BOTZONE_", "CRYSTAPLY_"))
    }
    env.update(
        CRYSTAPLY_TIME_MS=str(args.time_ms),
        CRYSTAPLY_NN_MODEL=str(model),
    )
    players = []
    for i, path in enumerate(binaries):
        keep = not (args.single_b if i else args.single_a)
        settings = env | {
            "CRYSTAPLY_KEEP_RUNNING": str(int(keep)),
            "CRYSTAPLY_REUSE_TREE": str(int(i and args.reuse_b)),
        }
        players.append(([str(path)], settings, keep))
    if args.reuse_b and args.single_b:
        raise ValueError("Expected persistent PUCT candidate")
    plan = dict(
        game=args.game,
        seed=args.seed,
        seeds=seeds,
        order=order,
        pairs=args.pairs,
        plies=args.plies,
        time_ms=args.time_ms,
        timeout_ms=args.timeout_ms,
        restart=args.restart,
        persistent=[p[2] for p in players],
        reuse_b=args.reuse_b,
        binaries=list(map(digest, binaries)),
        model=model_id,
        confirm=args.confirm,
        superiority=args.superiority,
        threshold=80,
        procedure="paired-mixture-v1",
        openings="uniform-legal-actions-v2",
    )
    args.out.mkdir(parents=True, exist_ok=False)

    def save(name, record):
        raw = json.dumps(record, indent=2).encode()
        with (args.out / name).open("xb") as f:
            f.write(raw)
        return hashlib.sha256(raw).hexdigest()

    save("plan.json", plan)
    hashes = {}
    test = Evidence()
    started = time.perf_counter()
    for i, seed in enumerate(seeds):
        moves = opening(args.game, args.plies, seed)
        games = []
        for j, seat in enumerate(order[i]):
            record = play(
                args.game, players, moves, i, seat, args.timeout_ms, args.restart
            )
            filename = f"{i:05}-{j}.json"
            hashes[filename] = save(filename, record)
            audit(record, plan)
            if args.confirm and record["fault"]:
                save(
                    "report.json",
                    dict(
                        status="invalid",
                        fault=record["fault"],
                        winner=record["winner"],
                        pairs=i,
                        crossings={},
                    ),
                )
                raise RuntimeError("Game fault invalidated the confirmation series")
            games.append(record)
        score = score_pair(i, games, order[i])
        test.add(score)
        if args.confirm and (0.50 if args.superiority else 0.48) in test.crossings:
            break
    if plan["binaries"] != list(map(digest, binaries)) or model_id != digest(model):
        raise ValueError("Match inputs changed during play")
    if json.loads((args.out / "plan.json").read_bytes()) != plan:
        raise ValueError("Match plan changed during play")
    report = summarize(checked_pairs(args.out, plan, hashes), plan)
    report["game_digests"] = hashes
    report["elapsed"] = time.perf_counter() - started
    save("report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "game_digests"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=RULES)
    for name in ("baseline", "candidate", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--plies", type=int, default=4)
    parser.add_argument("--restart", type=int, default=0)
    parser.add_argument("--time-ms", type=int, required=True)
    parser.add_argument("--timeout-ms", type=int, required=True)
    parser.add_argument("--single-a", action="store_true")
    parser.add_argument("--single-b", action="store_true")
    parser.add_argument("--reuse-b", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--superiority", action="store_true")
    run(parser.parse_args())
