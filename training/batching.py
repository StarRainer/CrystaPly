"""Shared offline scheduling controls. Importing this module needs only Python."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .model_format import validate_weights
from .shards import digest
from .supervisor import check_timeout, monitor

REMOTE = ("torch-cpu", "cuda", "cuda-graph")


def add_options(parser):
    parser.add_argument(
        "--check-inference",
        action="store_true",
        help="compare every external evaluation with Rust (always on for Amazons)",
    )
    parser.add_argument(
        "--fixed-shape",
        action="store_true",
        help="use one graph shape even for tail batches",
    )
    parser.add_argument(
        "--profile", action="store_true", help="time CUDA transfers and forward passes"
    )
    parser.add_argument(
        "--gpu-mib", type=int, default=1536, help="CUDA allocator allowance"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60,
        help="maximum seconds without protocol progress",
    )
    parser.add_argument(
        "--backend", choices=("cpu", "batch-cpu", *REMOTE), default="cpu"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="maximum leaves evaluated together"
    )
    parser.add_argument(
        "--active-roots",
        type=int,
        default=128,
        help="concurrent independent searches per worker",
    )
    parser.add_argument(
        "--tree-mib",
        type=int,
        default=512,
        help="total memory allowance for active search trees",
    )
    parser.add_argument(
        "--wait-us",
        type=int,
        default=2000,
        help="maximum time assembling a batch after its first leaf",
    )


def limits(args, workers):
    if not (
        1 <= args.batch_size <= 512
        and 1 <= args.active_roots <= 4096
        and args.tree_mib >= workers > 0
        and 0 <= args.wait_us <= 1_000_000
    ):
        raise ValueError("Invalid batch size, active roots, memory allowance or wait")
    return [
        str(n)
        for n in (
            args.batch_size,
            args.active_roots,
            args.tree_mib // workers,
            "fixed" if args.fixed_shape else args.wait_us,
        )
    ]


def stage_model(path, directory, game, expected):
    """Validate exactly the weights supplied to the native workers."""
    data = path.read_bytes()
    validate_weights(data, game, local=True)
    snapshot = Path(directory) / "teacher.bin"
    snapshot.write_bytes(data)
    if digest(snapshot) != expected:
        raise ValueError("Model changed before launching search workers")
    return snapshot


def run_worker(command, *, payload=None, stream=None):
    """Read the native worker's report or surface its diagnostic on failure."""
    result = subprocess.run(
        command, input=payload, stdout=stream, stderr=subprocess.PIPE
    )
    if result.returncode:
        detail = result.stderr[-512:].decode("utf8", "replace").strip()
        raise ValueError(f"Worker exited {result.returncode}: {detail}")
    return result.stderr


def batch_report(raw, args, workers):
    """An older CPU worker may silently ignore the batching switches."""
    if not raw:
        raise ValueError("Missing batch worker report")
    report = json.loads(raw)
    check_scheduler(report, args, workers)
    return report


def check_scheduler(report, args, workers, decisions=1):
    """A search always evaluates its root. Random openings may need no search."""
    sizes = report.get("batch_sizes")
    peak = report.get("peak_reserved")
    if (
        not isinstance(sizes, dict)
        or type(peak) is not int
        or type(report.get("evaluations")) is not int
    ):
        raise ValueError("Incomplete batch worker accounting")
    total = 0
    for key, count in sizes.items():
        width = int(key)
        if not (
            1 <= width <= min(args.batch_size, args.active_roots)
            and type(count) is int
            and count > 0
        ):
            raise ValueError("Invalid batch histogram")
        total += width * count
    if (
        total != report["evaluations"]
        or total < decisions
        or (not decisions and (total or peak))
        or (decisions and not 0 < peak <= (args.tree_mib // workers) * 1024**2)
    ):
        raise ValueError("Unexpected batch worker accounting")


def requires_reference(args):
    # Transformed CPU convolutions and external FP32 kernels can disagree
    # beyond the value tolerance on rare Amazons leaves.
    return args.backend in REMOTE and (args.game == "amazons" or args.check_inference)


def check_external(report, decisions, args):
    """Count observed root requests independently of the worker summary."""
    if report.get("wire", {}).get("roots") != decisions:
        raise ValueError("Missing or extra external root evaluations")
    check_scheduler(report["scheduler"], args, 1, decisions)
    if requires_reference(args):
        wire = report["wire"]
        checked = wire.get("checked")
        if type(checked) is not int or checked != report["scheduler"]["evaluations"]:
            raise ValueError("Incomplete native inference checks")
        for key, limit in (("max_value_error", 2e-5), ("max_logit_error", 2e-4)):
            error = wire.get(key)
            if type(error) not in (int, float) or not 0 <= error < limit:
                raise ValueError("Invalid native inference error report")


def scheduler_options(args):
    if getattr(args, "backend", "cpu") == "cpu":
        return None
    check_timeout(args.timeout)
    return {
        key: getattr(args, key, None)
        for key in (
            "batch_size",
            "active_roots",
            "tree_mib",
            "wait_us",
            "fixed_shape",
            "profile",
            "gpu_mib",
            "timeout",
        )
    } | {"check_inference": requires_reference(args)}


def remote(
    args, model_id, command, payload, *, generation=False, trace=None, opponent=None
):
    """Keep the outer process responsive even if CUDA or a pipe hangs."""
    cmd = [
        *map(str, command),
        "--remote",
        *limits(args, 1),
        "check" if requires_reference(args) else "run",
    ]
    config = dict(
        game=args.game,
        opponent=opponent,
        generation=generation,
        trace=str(trace) if trace is not None else None,
        cmd=cmd,
        model=str(args.model),
        model_id=model_id,
        inference=dict(
            backend=args.backend,
            batch_size=args.batch_size,
            fixed=args.fixed_shape,
            profile=args.profile,
            memory_mib=args.gpu_mib,
        ),
    )
    with TemporaryDirectory(prefix="crystaply-") as path:
        root = Path(path)
        (root / "job.json").write_text(json.dumps(config), encoding="utf8")
        (root / "input").write_bytes(payload)
        monitor([sys.executable, "-m", "training.inference_worker", path], args.timeout)
        report = json.loads((root / "report.json").read_text(encoding="utf8"))
        return (root / "result").read_bytes(), report
