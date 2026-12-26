"""A fixed CPB2 payload driver for measuring pipe costs without running search."""

from collections import deque
from contextlib import contextmanager
from pathlib import Path
import secrets
import subprocess
import sys

from .leaf_trace import load_trace
from .wire import receive, send


def drive(source, sink, requests, job, depth):
    """Write at most depth requests, then read before writing the next frame.

    Both ends follow this same schedule, including drains at window boundaries.
    No pair of writes can block each other even when both frames exceed a pipe.
    """
    if depth not in (1, 2) or receive(source, job) != (b"G", b""):
        raise ValueError("Bad replay start")
    pending = deque()

    def collect():
        kind, reply = receive(source, job)
        if kind != b"R":
            raise ValueError("Expected a replay reply")
        pending.popleft().check(reply)

    for req in requests:
        while pending and pending[0].window != req.window:
            collect()
        send(sink, b"E", job, req.frame)
        pending.append(req)
        if len(pending) == depth:
            collect()
    while pending:
        collect()
    send(sink, b"Z", job)


class Peer:
    def __init__(self, proc, job):
        self.proc = proc
        self.job = job

    def start(self):
        send(self.proc.stdin, b"G", self.job)

    def request(self):
        kind, frame = receive(self.proc.stdout, self.job)
        if kind != b"E":
            raise ValueError("Expected a replay request")
        return frame

    def reply(self, data):
        send(self.proc.stdin, b"R", self.job, data)

    def end(self):
        if receive(self.proc.stdout, self.job) != (b"Z", b""):
            raise ValueError("Incomplete pipe replay")


@contextmanager
def connect(args, trace_id):
    """The existing monitor covers this child and the inference worker."""
    job = secrets.randbits(64)
    command = [
        sys.executable,
        "-S",
        "-m",
        "training.leaf_pipe",
        args.trace,
        args.model,
        str(job),
        str(args.depth),
        str(args.repeat),
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        try:
            if receive(proc.stdout, job) != (b"K", bytes.fromhex(trace_id)):
                raise ValueError("Replay peer loaded a different trace")
            yield Peer(proc, job)
            if proc.wait(timeout=5) or proc.stdout.read(1):
                raise ValueError("Replay peer failed or sent trailing bytes")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    trace, model, job, depth, repeat = sys.argv[1:]
    info, requests = load_trace(Path(trace), Path(model).read_bytes())
    send(sys.stdout.buffer, b"K", int(job), bytes.fromhex(info["trace_id"]))
    for _ in range(int(repeat)):
        drive(sys.stdin.buffer, sys.stdout.buffer, requests, int(job), int(depth))
