"""Private child entry point. Only the supervisor publishes completed output."""

import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
import time

from .supervisor import drain, start_worker
from .wire import exchange, replay_windows


def run(root):
    started = time.perf_counter()
    config = json.loads((root / "job.json").read_text(encoding="utf8"))
    from .inference import Inference

    model = Path(config["model"]).read_bytes()
    runner = Inference(model, config["game"], **config["inference"])
    if runner.model_id != config["model_id"]:
        raise ValueError("The model changed before inference")
    ready = time.perf_counter()

    def progress():
        os.write(sys.stdout.fileno(), b".")

    progress()
    errors = bytearray()
    windows = replay_windows((root / "input").read_bytes())
    proc = subprocess.Popen(
        config["cmd"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    reader = Thread(target=drain, args=(proc.stderr, errors), daemon=True)
    reader.start()
    try:
        with (root / "result").open("xb") as out:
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
            )
        if proc.wait(timeout=5) != 0:
            raise RuntimeError("Search worker exited after its last frame")
    except BaseException as exc:
        if proc.poll() is None:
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
        wire=wire,
        inference=runner.report(),
        scheduler=json.loads(errors),
        startup_seconds=ready - started,
        total_seconds=time.perf_counter() - started,
    )
    if report["scheduler"]["evaluations"] != report["inference"]["rows"]:
        raise ValueError("Incomplete search evaluations")
    (root / "report.json").write_text(json.dumps(report), encoding="utf8")


if __name__ == "__main__":
    start_worker()
    run(Path(sys.argv[1]))
