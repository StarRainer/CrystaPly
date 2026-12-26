"""Run a Rust generator in a fresh directory and bind its inputs to a v2 shard."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from .batching import (
    REMOTE,
    add_options as add_batch_options,
    check_external,
    check_scheduler,
    limits,
    remote,
    scheduler_options,
)
from .publish import publish

MAGIC = {"ataxx": b"CPAX02\0\0", "amazons": b"CPAZ02\0\0"}


def add_options(parser):
    add_batch_options(parser)
    parser.add_argument(
        "--reuse-tree",
        action="store_true",
        help="inherit the sampled subtree in native CPU PUCT self-play",
    )

    parser.add_argument(
        "--eval-cache",
        type=int,
        default=0,
        metavar="ENTRIES",
        help="per-game native PUCT evaluation slots (0 disables, maximum 1024)",
    )


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_shard(path, expected=None):
    """Bind the exact buffer consumed by replay, even across path replacement."""
    raw = memoryview(Path(path).read_bytes())
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Replayed bytes do not match the expected shard")
    return raw


def cache_path(path, game):
    with path.open("rb") as stream:
        if stream.read(8) != MAGIC[game]:
            raise ValueError(f"Expected a v2 {game} shard. Regenerate older files.")
    return path.with_name(f"{path.name}.{game}-{digest(path)}.npz")


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def manifest(path, game):
    data = json.loads(path.with_name("manifest.json").read_text(encoding="utf8"))
    if (
        data["game"] != game
        or data["format"] != 2
        or data["dataset_id"] != digest(path)
    ):
        raise ValueError("Manifest does not match this shard")
    return data


def game_windows(args):
    # Leave at least half the budget for live trees. Rust checks the same
    # conservative episode bound again before opening each window.
    largest = (
        401 * (15 + 6 * 408) + 11 if args.game == "ataxx" else 112 * (49 + 6 * 108)
    )
    retained = largest * 3 + 32 * 1024
    n = max(1, min(args.active_roots, 512, args.tree_mib * 1024**2 // retained // 2))
    end = args.start + args.games
    return b"".join(
        f"{start} {min(end - start, n)}\n".encode()
        for start in range(args.start, end, n)
    )


def check_native(
    report,
    reuse,
    capacity,
    decisions,
    simulations,
    opportunities,
    overshoots,
    available,
):
    """Bound inherited work using consecutive sampled edges in the actual shard."""
    fields = (
        "decisions",
        "hits",
        "over_budget",
        "inherited",
        "simulations",
        "evaluations",
        "eval_cache",
        "cache_hits",
    )
    if not isinstance(report, dict) or any(
        type(report.get(key)) is not int or report[key] < 0 for key in fields
    ):
        raise ValueError("Missing native search accounting")
    fresh = decisions - report["hits"]
    requests = report["evaluations"] + report["cache_hits"]
    if (
        report.get("reuse_tree") is not reuse
        or report["eval_cache"] != capacity
        or (not capacity and report["cache_hits"])
        or (decisions > 0 and report["evaluations"] == 0)
        or report["decisions"] != decisions
        or report["hits"] > opportunities
        or report["over_budget"] > overshoots
        or report["inherited"] > available
        or (not report["hits"] and report["inherited"])
        or (not reuse and (report["hits"] or report["over_budget"]))
        or report["simulations"] + report["inherited"] != simulations
        or not fresh <= requests <= fresh + report["simulations"]
    ):
        raise ValueError("Inconsistent native search accounting")


def inspect_games(path, info):
    """Replay every move and verify the complete ordered range before publishing."""
    from .annotations import decisions
    from .targets import Proof
    from .sampling import Schedule

    next_id = info["generation_seed"]
    current = last = None
    searched = training = proved = simulations = early = 0
    reuse = info.get("reuse_tree", False)
    opportunities = overshoots = available = 0
    for row in decisions(
        path, info["game"], dataset_id=info["dataset_id"], ordered=True
    ):
        if current != row.game:
            if row.game != next_id:
                raise ValueError("Unexpected or missing game ID")
            if last:
                last.check_terminal(require_win_proof=info["search"] == "puct")
            last = None
            schedule = Schedule(row, info)
            current = row.game
            next_id += 1
        schedule.check(row)
        if reuse and last is not None and row.target is not None:
            # The first visit expands the child. Only later visits can
            # contribute to the next target's action distribution.
            inherited = last.visits[last.actions.index(last.played_action)] - 1
            if inherited > row.target.budget:
                overshoots += 1
            else:
                opportunities += 1
                available += inherited
        last = row.target
        if row.target is None:
            continue
        target = row.target
        searched += 1
        training += row.game % 20 != 0
        proved += target.proof != Proof.UNKNOWN
        count = sum(target.visits)
        early += target.proof == Proof.UNKNOWN and count < target.budget
        simulations += count
    if last:
        last.check_terminal(require_win_proof=info["search"] == "puct")
    if next_id != info["generation_seed"] + info["games"]:
        raise ValueError("Missing final game")
    if info["search"] == "puct" and early:
        raise ValueError("Unproven self-play decision stopped before its budget")
    capacity = info.get("eval_cache", 0)
    if reuse or capacity or (info.get("backend") == "cpu" and info.get("report")):
        check_native(
            info.get("report"),
            reuse,
            capacity,
            searched,
            simulations,
            opportunities,
            overshoots,
            available,
        )
    return dict(
        decisions=searched,
        training=training,
        held_out=searched - training,
        proved=proved,
        simulations=simulations,
        unresolved_short=early,
    )


def run_generator(args, cmd, info):
    if args.backend in REMOTE:
        payload = game_windows(args)
        ack, report = remote(args, info["model_id"], cmd, payload, generation=True)
        if ack != payload:
            raise ValueError("Incomplete or reordered generation windows")
        return report
    if args.backend == "batch-cpu":
        cmd.extend(["--batch-cpu", *limits(args, 1)])
        result = subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
        return {"scheduler": json.loads(result.stderr)}
    if info["reuse_tree"]:
        cmd.append("--reuse-tree")
    if info["eval_cache"]:
        cmd.extend(["--eval-cache", str(info["eval_cache"])])
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    if not result.stdout and not (info["reuse_tree"] or info["eval_cache"]):
        # UCT and older native generators have no search report.
        return {}
    return json.loads(result.stdout)


def generate(args):
    if not (0 <= args.start < args.start + args.games <= 2**63):
        raise ValueError("Expected a nonempty range of nonnegative signed game IDs")
    if not (0 < args.visits < 2**32 and 0 < args.workers < 2**63):
        raise ValueError("Invalid visit or worker count")
    for schedule in (args.deepen, args.sharpen):
        if schedule and not (0 <= schedule[0] < 2**63 and 0 < schedule[1] < 2**32):
            raise ValueError("Invalid sampling schedule")
    if args.deepen and not 0 < args.visits * args.deepen[2] < 2**32:
        raise ValueError("Invalid multiplied visit count")
    generator = args.generator.resolve(strict=True)
    model = args.model
    info = dict(
        format=2,
        game=args.game,
        engine_commit=revision(),
        generator_id=digest(generator),
        model_id=digest(model) if model else None,
        search="uct" if args.game == "amazons" and not model else "puct",
        generation_seed=args.start,
        games=args.games,
        visits=args.visits,
        workers=args.workers,
        reuse_tree=args.reuse_tree,
        eval_cache=args.eval_cache,
        deepen=args.deepen,
        sharpen=args.sharpen,
    )
    if not 0 <= args.eval_cache <= 1024:
        raise ValueError("Expected 0 to 1024 evaluation slots per game")
    if (args.reuse_tree or args.eval_cache) and (
        args.backend != "cpu" or info["search"] != "puct"
    ):
        raise ValueError("Reuse requires native CPU PUCT self-play")
    if args.backend != "cpu":
        limits(args, 1)
        if not model or args.workers != 1:
            raise ValueError("Batch generation requires a model and one worker")
    if args.check_inference and args.backend not in REMOTE:
        raise ValueError("Inference checking requires an external backend")
    dest = args.directory
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    info.update(backend=args.backend, scheduler=scheduler_options(args))
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        shard = stage / "selfplay.bin"
        cmd = [
            generator,
            shard,
            *(str(n) for n in (args.start, args.games, args.visits, args.workers)),
        ]
        if model:
            snapshot = Path(tmp) / "teacher.bin"
            snapshot.write_bytes(model.read_bytes())
            if digest(snapshot) != info["model_id"]:
                raise ValueError("Model changed before generation")
            cmd.append(snapshot)
        for name in ("deepen", "sharpen"):
            if info[name]:
                cmd.extend([f"--{name}", *map(str, info[name])])
        info["report"] = run_generator(args, cmd, info)
        finished = time.perf_counter()
        info["dataset_id"] = digest(shard)
        info["stats"] = inspect_games(shard, info)
        decisions = info["stats"]["decisions"]
        if args.backend in REMOTE:
            check_external(info["report"], decisions, args)
        elif args.backend == "batch-cpu":
            check_scheduler(info["report"]["scheduler"], args, 1, decisions)
        info["generation_seconds"] = finished - started
        info["validation_seconds"] = time.perf_counter() - finished
        record = stage / "manifest.json"
        with record.open("x", encoding="utf8") as f:
            json.dump(info, f, indent=2, allow_nan=False)
        if manifest(shard, args.game) != info:
            raise ValueError("Manifest changed during generation")
        if digest(generator) != info["generator_id"] or (
            model and not digest(model) == info["model_id"] == digest(snapshot)
        ):
            raise ValueError("Generator or model changed during generation")
        publish(stage, dest)
    print(dest / "selfplay.bin")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=MAGIC)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--start", type=int, default=0, help="first game ID and seed")
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--visits", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deepen", type=int, nargs=3)
    parser.add_argument("--sharpen", type=int, nargs=2)
    add_options(parser)
    generate(parser.parse_args())
