"""Private child entry point. Only the supervisor publishes completed output."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time

from .leaf_trace import Recorder
from .supervisor import drain, start_worker
from .wire import Layout, exchange, replay_windows


def run(root, progress):
    started = time.perf_counter()
    config = json.loads((root / "job.json").read_text(encoding="utf8"))
    from .inference import Inference

    model = Path(config["model"]).read_bytes()
    opponent = config.get("opponent")
    runner = Inference(
        model, config["game"], checkpoint=opponent is not None, **config["inference"]
    )
    if runner.model_id != config["model_id"]:
        raise ValueError("The model changed before inference")
    layout = None
    if opponent is not None:
        import numpy as np

        native = Path(opponent["path"]).read_bytes()
        if hashlib.sha256(native).hexdigest() != opponent["sha256"]:
            raise ValueError("The native opponent changed before the match")
        layout = Layout.inspect(native, config["game"])
        if layout.planes != runner.inputs:
            raise ValueError("Teacher and opponent feature layouts differ")
        # Bind the worker to both files, including their split point.
        model = len(native).to_bytes(8, "little") + native + model
        # Keep lazy kernel initialization outside the first turn's clock.
        runner.predict(
            np.zeros((1, runner.inputs), dtype=np.uint64),
            np.zeros((1, 1), dtype=np.uint16),
        )
        runner.reset_metrics()
    ready = time.perf_counter()

    progress()
    errors = bytearray()
    payload = (root / "input").read_bytes()
    windows = (
        payload.splitlines(keepends=True)
        if config.get("generation")
        else replay_windows(payload)
    )
    proc = subprocess.Popen(
        config["cmd"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    reader = Thread(target=drain, args=(proc.stderr, errors), daemon=True)
    reader.start()
    try:
        with ExitStack() as files:
            out = files.enter_context((root / "result").open("xb"))
            record = None
            if config.get("trace"):
                record = Recorder(files.enter_context(Path(config["trace"]).open("xb")))
            wire = exchange(
                proc.stdout,
                proc.stdin,
                model,
                config["game"],
                windows,
                runner.batch_size,
                runner.evaluate,
                out.write,
                progress,
                record=record,
                layout=layout,
            )
        if proc.wait(timeout=5) != 0:
            raise RuntimeError("Search worker exited after its last frame")
    except BaseException as exc:
        # A rejected window arrives just before Rust prints its diagnostic.
        # Bound the grace period for a peer stuck waiting for a reply.
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        reader.join(timeout=1)
        if errors:
            exc.add_note(errors[-512:].decode("utf8", "replace"))
        raise
    finally:
        reader.join(timeout=1)
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
    report = dict(
        wire=wire["wire"],
        inference=runner.report(),
        scheduler=wire["scheduler"],
        startup_seconds=ready - started,
        total_seconds=time.perf_counter() - started,
    )
    expected = report["inference"]["rows"]
    if report["scheduler"]["evaluations"] != expected or report["wire"]["checked"] != (
        expected if config["cmd"][-1] == "check" else 0
    ):
        raise ValueError("Incomplete search evaluations")
    (root / "report.json").write_text(json.dumps(report), encoding="utf8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), start_worker())
