"""Replay a fixed, local leaf trace under supervision. Never advance a tree."""

import argparse
from collections import Counter, deque
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
import time

from .leaf_pipe import connect
from .leaf_trace import load_trace
from .supervisor import monitor, start_worker
from .wire import BATCH, ROW, Batch, Layout, LeafLedger


def percentiles(samples):
    values = sorted(samples)
    return {f"p{q}": values[(len(values) - 1) * q // 100] for q in (50, 95, 99)}


def describe(requests, runner, layout):
    widths = Counter()
    shapes = Counter()
    actions = rows = total = 0
    for i, req in enumerate(requests, 1):
        batch = Batch.parse(req.frame, layout, i, runner.batch_size)
        widths[batch.width] += 1
        shapes[runner.shape(batch.rows)] += 1
        rows += batch.rows
        actions += sum(row[2] for row in ROW.iter_unpack(batch.tokens[BATCH.size :]))
        total += runner.shape(batch.rows)
    return dict(
        batches=len(requests),
        windows=requests[-1].window,
        rows=rows,
        arrival_seconds=requests[-1].offset_ns / 1e9,
        shapes=shapes,
        widths=widths,
        actions=actions,
        row_fill=rows / total,
        action_fill=actions / (total * layout.columns),
    )


def slot_inputs(batch, layout):
    """Views into the immutable trace after a complete checked preflight."""
    import numpy as np

    return (
        np.frombuffer(batch.boards, dtype="<u8").reshape(batch.rows, layout.planes),
        np.frombuffer(batch.ids, dtype="<u2").reshape(batch.rows, batch.width),
        np.frombuffer(batch.tokens, dtype="<i8", offset=BATCH.size).reshape(
            batch.rows, 2
        ),
    )


def run_pass(
    requests, layout, runner, progress, *, prepared=None, paced=False, peer=None
):
    """Drain every window in FIFO order. A lane owns its input through delivery."""
    pending = deque()
    ledger = LeafLedger()
    latency = []
    intervals = []
    peak = rows = last_window = 0
    check_ns = slept_ns = 0
    runner.reset_metrics()

    def deliver():
        nonlocal check_ns, previous
        lane, request, batch, started = pending.popleft()
        if prepared is not None:
            slot = runner.slots[runner.shape(batch.rows), lane]
            raw, ids = slot.finish()
            reply = batch.reply(ids.tobytes(), raw.tobytes())
        else:
            reply = runner.finish(lane)
        if peer:
            peer.reply(reply)
        else:
            checking = time.perf_counter_ns()
            request.check(reply)
            check_ns += time.perf_counter_ns() - checking
        now = time.perf_counter_ns()
        latency.append((now - started) / 1e6)
        intervals.append((now - previous) / 1e6)
        previous = now
        if len(latency) % 64 == 0:
            progress()

    start = previous = time.perf_counter_ns()
    if peer:
        peer.start()
    for i, req in enumerate(requests):
        if last_window != req.window:
            while pending:
                deliver()
            ledger.close_window()
            last_window = req.window
        if paced:
            target = start + req.offset_ns
            while pending and time.perf_counter_ns() < target:
                deliver()
            before = time.perf_counter_ns()
            if before < target:
                time.sleep((target - before) / 1e9)
                slept_ns += time.perf_counter_ns() - before
        started = time.perf_counter_ns()
        lane = i % runner.depth
        if prepared is not None:
            batch, tensors = prepared[i]
            runner.slots[runner.shape(batch.rows), lane].submit(*tensors)
        else:
            frame = peer.request() if peer else req.frame
            batch = Batch.parse(frame, layout, i + 1, runner.batch_size)
            ledger.accept(batch)
            runner.submit(batch, lane)
        pending.append((lane, req, batch, started))
        peak = max(peak, len(pending))
        rows += batch.rows
        if len(pending) == runner.depth:
            deliver()
    while pending:
        deliver()
    if peer:
        peer.end()
    elapsed = (time.perf_counter_ns() - start) / 1e9
    progress()
    return dict(
        seconds=elapsed,
        rows_per_second=rows / elapsed,
        ms_per_batch=elapsed * 1000 / len(requests),
        completion_interval_ms=percentiles(intervals),
        service_ms=percentiles(latency),
        peak_pending=peak,
        pacing_sleep_seconds=slept_ns / 1e9,
        local_reply_check_seconds=check_ns / 1e9,
        device_seconds={k: runner.timings[k] for k in ("upload", "forward", "download")}
        if runner.profile and runner.device.type == "cuda"
        else None,
    )


def benchmark(args, progress):
    from .inference import Inference
    import torch

    started = time.perf_counter()
    model = Path(args.model).read_bytes()
    info, requests = load_trace(Path(args.trace), model)
    config = info["scheduler"]
    layout = Layout.inspect(model, info["game"])
    runner = Inference(
        model,
        info["game"],
        info["backend"],
        config["batch_size"],
        fixed=config["fixed_shape"],
        profile=args.profile,
        memory_mib=args.gpu_mib,
    )
    description = describe(requests, runner, layout)
    runner.prewarm(description["shapes"], args.depth)
    progress()
    prepared = None
    passes = []
    with torch.inference_mode():
        # Every mode first exercises the normal validation and prediction path.
        warmup = requests if args.mode == "slot" else requests[:32]
        run_pass(warmup, layout, runner, progress)
        if args.mode == "slot":
            if runner.report()["layout_digest"] != info["layout_digest"]:
                raise ValueError("Preflight layout changed")
            prepared = []
            for i, request in enumerate(requests, 1):
                batch = Batch.parse(request.frame, layout, i, runner.batch_size)
                prepared.append((batch, slot_inputs(batch, layout)))
        driver = (
            connect(args, info["trace_id"]) if args.mode == "pipe" else nullcontext()
        )
        with driver as peer:
            setup = time.perf_counter() - started
            for _ in range(args.repeat):
                result = run_pass(
                    requests,
                    layout,
                    runner,
                    progress,
                    prepared=prepared,
                    paced=args.paced,
                    peer=peer,
                )
                if prepared is None and (
                    runner.order.hexdigest() != info["layout_digest"]
                    or runner.actual != info["rows"]
                ):
                    raise ValueError("Replay order, shape or row count changed")
                passes.append(result)
    report = runner.report()
    return dict(
        game=info["game"],
        backend=info["backend"],
        model_id=info["model_id"],
        trace_id=info["trace_id"],
        workload_id=info["workload_id"],
        layout_digest=info["layout_digest"],
        native_checked_at_capture=info["checked"],
        device=report["device"],
        torch_version=report["torch_version"],
        cuda=report["cuda"],
        peak_device_bytes=report["peak_device_bytes"],
        setup_seconds=setup,
        mode=args.mode,
        paced=args.paced,
        depth=args.depth,
        profile=args.profile,
        trace=description,
        passes=passes,
        median_rows_per_second=statistics.median(p["rows_per_second"] for p in passes),
    )


def main():
    # Keep CUDA initialization and blocking I/O inside the existing watchdog.
    if sys.argv[1:2] == ["--worker"]:
        progress = start_worker()
        root = Path(sys.argv[2])
        args = argparse.Namespace(
            **json.loads((root / "job").read_text(encoding="utf8"))
        )
        result = benchmark(args, progress)
        (root / "report").write_text(json.dumps(result), encoding="utf8")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--model", required=True)
    parser.add_argument("--depth", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--mode", choices=("service", "slot", "pipe"), default="service"
    )
    parser.add_argument(
        "--paced", action="store_true", help="honor recorded CPB2 arrivals"
    )
    parser.add_argument(
        "--profile", action="store_true", help="measure GPU stages with CUDA events"
    )
    parser.add_argument("--gpu-mib", type=int, default=1536)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1 or args.repeat > 100:
        parser.error("expected 1 to 100 passes")
    if args.paced and args.mode != "service":
        parser.error("pacing is available only in service mode")
    with TemporaryDirectory(prefix="crystaply-") as folder:
        root = Path(folder)
        (root / "job").write_text(json.dumps(vars(args)), encoding="utf8")
        monitor(
            [sys.executable, "-m", "training.leaf_bench", "--worker", folder],
            args.timeout,
        )
        print((root / "report").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
