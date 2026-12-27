"""Re-search sampled training decisions with persistent, fixed-visit Rust workers."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time

from .annotations import GAME, SIZE, decisions, decode, match_replay, save, validate
from .batching import (
    REMOTE,
    add_options,
    batch_report,
    check_external,
    limits,
    remote,
    scheduler_options,
)
from .generate import MAGIC, digest, manifest, revision
from .targets import Proof


class Replay:
    """Index validated records once, falling back to streaming on large shards.

    Full action and visit tuples survive only for selected rows. The estimate
    covers the retained source buffer plus the per-decision Python objects.
    """

    def __init__(self, path, game, index_mib=256, dataset_id=None):
        self.dataset_id = dataset_id
        self.path = path
        self.game = game
        self.rows = None
        capacity = (index_mib * 1024**2 - path.stat().st_size) // 640
        if capacity > 0:
            rows = []
            for row in decisions(path, game, compact=True, dataset_id=dataset_id):
                if len(rows) >= capacity:
                    return
                rows.append(row)
            self.rows = rows

    def __iter__(self):
        if self.rows is not None:
            return iter(self.rows)
        return decisions(self.path, self.game, dataset_id=self.dataset_id)


def select(rows, count, sampling, seed, per_game=None):
    """Sample without replacement. Stratification balances phases, space and branching."""
    rng = random.Random(seed)
    if count < 1 or (per_game is not None and per_game < 1):
        raise ValueError("Sample sizes must be positive")
    buckets = defaultdict(list)
    for gid, group in groupby(rows, key=lambda r: r.game):
        if gid % 20 == 0:
            continue
        choices = [r for r in group if r.target is not None]
        if per_game and len(choices) > per_game:
            choices = rng.sample(choices, per_game)
        for row in choices:
            bucket = ()
            if sampling == "stratified":
                bucket = (
                    row.phase,
                    row.empty // 10,
                    row.target.action_count.bit_length(),
                )
            elif sampling != "uniform":
                raise ValueError("Unknown sampling mode")
            buckets[bucket].append(row.key)
    if sum(map(len, buckets.values())) < count:
        raise ValueError("Too few eligible training decisions for the requested sample")
    active = list(buckets.values())
    for bucket in active:
        rng.shuffle(bucket)
    selected = set()
    while len(selected) < count:
        rng.shuffle(active)
        for bucket in active:
            selected.add(bucket.pop())
            if len(selected) == count:
                break
        active = [b for b in active if b]
    return selected


def requests(path, game, selected, factor, workers, *, replay=None):
    """Assign whole games to workers. Send zero budgets for replay-only moves."""
    batches = [bytearray() for _ in range(workers)]
    expected = {}
    jobs = 0
    source = decisions(path, game) if replay is None else replay
    for gid, group in groupby(source, key=lambda r: r.game):
        rows = list(group)
        if not any(r.key in selected for r in rows):
            continue
        fields = [gid, *rows[0].opening]
        for row in rows:
            visits = 0
            if row.key in selected:
                target = row.original()
                expected[row.key] = target
                visits = target.budget * factor
                if visits >= 2**32:
                    raise ValueError("Search multiplier exceeds the visit range")
            fields.extend((row.played, visits))
        batches[jobs % workers].extend(
            (" ".join(map(str, fields)) + "\n").encode("ascii")
        )
        jobs += 1
    if expected.keys() != selected:
        raise ValueError("Incomplete source replay")
    return expected, [batch for batch in batches if batch]


def compare(expected, results, factor, verify):
    if expected.keys() != results.keys():
        raise ValueError("Worker returned the wrong decision set")
    changes = proofs = visits = corrected = elapsed = 0
    for key, original in expected.items():
        row = results[key]
        validate(original, row, factor)
        if verify and (
            row.best != original.best_action
            or row.proof != original.proof
            or row.value != original.root_value
            or row.actions != original.actions
            or row.visits != original.visits
        ):
            raise ValueError(f"Search failed to reproduce {key}")
        changes += row.best != original.best_action
        proofs += row.proof != Proof.UNKNOWN
        corrected += row.proof == Proof.WIN and original.best_action != row.best
        visits += sum(row.visits)
        elapsed += row.elapsed_ns
    return dict(
        changed=changes,
        proofs=proofs,
        new_winning_choices=corrected,
        visits=visits,
        worker_seconds=elapsed / 1e9,
    )


def merge_frames(streams, expected):
    """Read at most one game ahead, undoing round-robin worker assignment."""
    payload = bytearray()
    for i, gid in enumerate(dict.fromkeys(k[0] for k in expected)):
        stream = streams[i % len(streams)]
        header = stream.read(SIZE.size)
        if len(header) != SIZE.size:
            raise ValueError("Missing search game")
        (size,) = SIZE.unpack(header)
        if not GAME.size < size <= 2 * 1024**2:
            raise ValueError("Invalid reanalysis game size")
        data = stream.read(size)
        if len(data) != size or GAME.unpack_from(data)[0] != gid:
            raise ValueError("Incomplete or out-of-order search game")
        payload.extend(header)
        payload.extend(data)
    if any(stream.read(1) for stream in streams):
        raise ValueError("Trailing worker results")
    return payload


def check_stops(results, reports):
    """A proof or an explicitly recorded capacity stop can save simulations."""
    limited = set()
    for report in reports:
        stats = report.get("scheduler", report)
        keys = stats.get("limited", [])
        if len(keys) != stats.get("full", 0):
            raise ValueError("Incomplete memory stop report")
        for key in map(tuple, keys):
            if (
                key in limited
                or key not in results
                or results[key].proof != Proof.UNKNOWN
            ):
                raise ValueError("Invalid memory stop")
            limited.add(key)
    for key, row in results.items():
        if (
            row.proof == Proof.UNKNOWN
            and sum(row.visits) != row.budget
            and key not in limited
        ):
            raise ValueError(f"Unexplained early stop at {key}")
    return len(limited)


def workload_digest(expected, factor):
    """Identify the same work across different scheduling and output orders."""
    digest = hashlib.sha256()
    for gid, index, phase in sorted(expected):
        budget = expected[gid, index, phase].budget * factor
        digest.update(struct.pack("<QHBI", gid, index, phase, budget))
    return digest.hexdigest()


def run(args):
    if not getattr(args, "trace_only", False):
        return _run(args)
    if args.backend not in REMOTE or args.output.suffix != ".bin":
        raise ValueError("Trace capture requires external inference and a .bin output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        return _run(args, trace=Path(directory) / "leaves.bin")


def _run(args, trace=None):
    start = previous = time.perf_counter()
    stages = {}

    def mark(stage):
        nonlocal previous
        now = time.perf_counter()
        stages[stage] = now - previous
        previous = now

    path = args.directory / "selfplay.bin"
    if args.factor < 1 or not 1 <= args.workers <= 256:
        raise ValueError("Expected a positive factor and 1 to 256 workers")
    backend = getattr(args, "backend", "cpu")
    if backend in REMOTE and (args.workers != 1 or args.verify):
        raise ValueError(
            "External inference requires one worker and no exact CPU verification"
        )
    if getattr(args, "check_inference", False) and backend not in REMOTE:
        raise ValueError("Prediction comparison requires an external evaluator")
    source = manifest(path, args.game)
    model_id = digest(args.model)
    if args.verify and source["format"] == 3:
        raise ValueError(
            "Reanalysis uses plain PUCT. Omit --verify for extended targets."
        )
    if args.verify and source.get("root_noise", [0])[0]:
        raise ValueError(
            "Reanalysis has clean priors. Omit --verify for noisy self-play."
        )
    if args.verify and (
        args.factor != 1
        or model_id != source["model_id"]
        or source.get("backend") in REMOTE
    ):
        raise ValueError("Verification needs the original neural teacher at factor 1")
    if args.output.exists():
        raise FileExistsError(args.output)
    worker = args.worker.resolve(strict=True)
    worker_id = digest(worker)
    mark("inputs")
    replay = Replay(
        path, args.game, getattr(args, "index_mib", 256), source["dataset_id"]
    )
    mark("index")
    selected = select(
        replay,
        args.samples,
        args.sampling,
        args.seed,
        args.per_game,
    )
    mark("sample")
    expected, batches = requests(
        path, args.game, selected, args.factor, args.workers, replay=replay
    )
    workload_id = workload_digest(expected, args.factor)
    mark("prepare")

    command = [worker, args.model]
    if backend == "batch-cpu":
        command.extend(["--batch-cpu", *limits(args, len(batches))])
    elif backend != "cpu" and backend not in REMOTE:
        raise ValueError("Unknown evaluation backend")

    def compute(batch, stream):
        result = subprocess.run(
            command, input=batch, stdout=stream, stderr=subprocess.PIPE
        )
        if result.returncode:
            raise ValueError(
                f"Worker exited {result.returncode}: {result.stderr[-512:]!r}"
            )
        stream.seek(0)
        if backend == "batch-cpu":
            return batch_report(result.stderr, args, len(batches))
        return json.loads(result.stderr) if result.stderr else {}

    if backend in REMOTE:
        payload, report = remote(args, model_id, command, batches[0], trace=trace)
        check_external(report, len(expected), args)
        reports = [report]
    else:
        from contextlib import ExitStack

        with tempfile.TemporaryDirectory() as folder, ExitStack() as files:
            snapshot = Path(folder) / "teacher.bin"
            snapshot.write_bytes(args.model.read_bytes())
            if digest(snapshot) != model_id:
                raise ValueError("Model changed before launching search workers")
            command[1] = snapshot
            streams = [
                files.enter_context(tempfile.TemporaryFile(dir=folder)) for _ in batches
            ]
            with ThreadPoolExecutor(max_workers=len(batches)) as pool:
                reports = list(pool.map(compute, batches, streams))
            payload = merge_frames(streams, expected)
    mark("search")
    results = decode(payload, args.game)
    if list(expected) != list(results):
        raise ValueError("Out-of-order search decisions")
    stats = compare(expected, results, args.factor, args.verify)
    stats["capacity_limited"] = check_stops(results, reports)
    mark("compare")

    def verify_inputs():
        if (
            model_id != digest(args.model)
            or worker_id != digest(worker)
            or source != manifest(path, args.game)
        ):
            raise ValueError("Reanalysis input changed during search")

    verify_inputs()
    info = dict(
        game=args.game,
        dataset_id=source["dataset_id"],
        model_id=model_id,
        search="puct",
        worker_id=worker_id,
        workload_id=workload_id,
        indexed=replay.rows is not None,
        backend=backend,
        worker_reports=list(reports),
        scheduler=scheduler_options(args),
        workers=args.workers,
        engine_commit=revision(),
        factor=args.factor,
        seed=args.seed,
        sampling=args.sampling,
        per_game=args.per_game,
        count=len(results),
        verified=args.verify,
        **stats,
    )
    mark("provenance")
    # Check proofs along the original trajectory before publishing any results.
    for _ in match_replay(replay, args.factor, results, expected):
        pass
    mark("align")
    if trace is None:
        save(args.output, info, payload, verify_inputs=verify_inputs)
    else:
        from .leaf_trace import seal

        verify_inputs()
        seal(trace, args.output, info)
    mark("save")
    seconds = previous - start
    report = dict(
        trace_only=trace is not None,
        rows=len(results),
        seconds=seconds,
        decisions_per_second=len(results) / seconds,
        stages=stages,
        **info,
    )
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=MAGIC)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--factor", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-game", type=int)
    parser.add_argument(
        "--sampling", choices=("uniform", "stratified"), default="uniform"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--index-mib",
        type=int,
        default=256,
        help="replay index allowance, zero disables indexing",
    )
    parser.add_argument(
        "--verify", action="store_true", help="require exact one-times reproduction"
    )
    parser.add_argument(
        "--trace-only",
        action="store_true",
        help="save only a private leaf replay instead of training annotations",
    )
    add_options(parser)
    run(parser.parse_args())
