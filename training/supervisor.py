"""Isolate blocking model and pipe calls from the job deadline."""

from contextlib import contextmanager, suppress
import os
import signal
import subprocess
import sys
from threading import Thread
import time


def drain(pipe, tail):
    """Drain continuously even if a failing worker emits more than a pipe."""
    while data := os.read(pipe.fileno(), 65536):
        tail.extend(data)
        del tail[:-8192]


def heartbeats(pipe, token, progress):
    """Only a complete progress message can renew the worker deadline."""
    buffer = bytearray()
    while chunk := os.read(pipe.fileno(), 65536):
        buffer.extend(chunk)
        if token in buffer:
            progress[0] = time.monotonic()
        del buffer[: -(len(token) - 1)]


def _job(process):
    """Windows kills descendants when the supervisor's last job handle closes."""
    import ctypes as c
    from ctypes import wintypes as w

    class Basic(c.Structure):
        _fields_ = [
            ("process", c.c_int64),
            ("job", c.c_int64),
            ("flags", w.DWORD),
            ("minimum", c.c_size_t),
            ("maximum", c.c_size_t),
            ("active", w.DWORD),
            ("affinity", c.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class Extended(c.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", c.c_uint64 * 6),
            ("memory", c.c_size_t * 4),
        ]

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    handle = w.HANDLE(kernel.CreateJobObjectW(None, None))
    if not handle:
        raise c.WinError(c.get_last_error())
    info = Extended()
    info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(
        handle, 9, c.byref(info), c.sizeof(info)
    ) or not kernel.AssignProcessToJobObject(handle, w.HANDLE(int(process._handle))):
        error = c.get_last_error()
        kernel.CloseHandle(handle)
        raise c.WinError(error)
    return lambda: kernel.CloseHandle(handle)


def _kill_group(pid):
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


@contextmanager
def isolated(command):
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=os.name != "nt",
    )
    cleanup = None
    try:
        # The child blocks before spawning Rust until containment is active.
        cleanup = _job(process) if os.name == "nt" else lambda: _kill_group(process.pid)
        yield process
    finally:
        if process.poll() is None:
            with suppress(OSError):
                process.stdin.close()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.5)
        if cleanup:
            cleanup()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        for pipe in (process.stdin, process.stdout, process.stderr):
            pipe.close()


def check_timeout(timeout):
    if not 0 < timeout <= 86400:
        raise ValueError("Expected a worker timeout in (0, 86400] seconds")


def monitor(command, timeout):
    """Require periodic progress from a separate inference process."""
    check_timeout(timeout)
    progress = [time.monotonic()]
    errors = bytearray()
    with isolated(command) as child:
        token = b"1" + os.urandom(15)
        readers = [
            Thread(target=drain, args=(child.stderr, errors), daemon=True),
            Thread(
                target=heartbeats, args=(child.stdout, token, progress), daemon=True
            ),
        ]
        for thread in readers:
            thread.start()
        child.stdin.write(token)
        child.stdin.flush()
        while child.poll() is None:
            remaining = timeout - (time.monotonic() - progress[0])
            if remaining <= 0:
                raise TimeoutError("Inference worker stopped making progress")
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=min(0.1, remaining))
        for thread in readers:
            thread.join(timeout=1)
        if child.returncode:
            raise RuntimeError(
                f"Inference worker exited {child.returncode}: {errors[-1024:].decode('utf8', 'replace')}"
            )


def start_worker():
    """Establish lifetime supervision before any CUDA import or Rust launch."""
    token = sys.stdin.buffer.read(16)
    if len(token) != 16 or not token.startswith(b"1"):
        raise RuntimeError("Missing supervisor")
    if os.name != "nt":
        # A separate sentinel still runs when Python or CUDA in the inference
        # process is stuck. The parent alone owns the control pipe's writer.
        if os.getpgrp() != os.getpid():
            raise RuntimeError("Expected an isolated worker process group")
        if os.fork() == 0:
            os.close(1)
            os.close(2)
            try:
                os.read(0, 1)
            finally:
                _kill_group(os.getpgrp())
                os._exit(1)
    # Job handles already guard parent death on Windows. A second CRT read
    # on descriptor zero can block DLL initialization during torch import.
    return lambda: os.write(sys.stdout.fileno(), token)
