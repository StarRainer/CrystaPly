"""Measure complete requests over live pipes and retain bounded timing evidence."""

import subprocess
import threading
import time

from botzone.smoke import MARKER

CAP = 4096
clock = time.perf_counter_ns


class Player:
    def __init__(self, command, env, seat, persistent):
        self.seat = seat
        self.persistent = persistent
        self.condition = threading.Condition()
        self.calls = []
        self.current = self.fault = None
        self.closing = False
        self.eof = None
        self.process = subprocess.Popen(
            command,
            env=env,
            bufsize=0,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def fail(self, reason, at=None):
        if not self.fault:
            self.fault = dict(reason=reason, seat=self.seat, at=at or clock())
        self.condition.notify_all()

    def read(self):
        while True:
            try:
                chunk = self.process.stdout.read(CAP + 1)
            except OSError:
                with self.condition:
                    if not self.closing and not self.fault:
                        self.fail("reader_error")
                return
            at = clock()
            with self.condition:
                call = self.current
                if not chunk:
                    self.eof = at
                    if not self.closing and (
                        self.persistent or not call or "ended" not in call
                    ):
                        self.fail("exit", at)
                    return
                if not call:
                    self.fail("unsolicited", at)
                    self.fault.update(
                        raw=chunk[:CAP].hex(),
                        received=len(chunk),
                        truncated=len(chunk) > CAP,
                    )
                    return
                remaining = CAP - len(call["raw"])
                call["raw"].extend(chunk[:remaining])
                call["chunks"].append([at, len(chunk)])
                if len(chunk) > remaining:
                    call["truncated"] = True
                    self.fail("output_limit", at)
                    return
                if "allowed" not in call or at < call["allowed"]:
                    self.fail("unsolicited", at)
                    return
                if "ended" in call:
                    self.fail("extra_output", at)
                    return
                if at > call["deadline"]:
                    self.fail("timeout", at)
                    return
                lines = call["raw"].split(b"\n")
                required = 2 if self.persistent else 1
                if len(lines) <= required:
                    continue
                if len(lines) != required + 1 or lines[-1]:
                    self.fail("extra_output", at)
                    return
                if self.persistent and lines[1].removesuffix(b"\r") != MARKER.encode():
                    self.fail("marker", at)
                    return
                call["ended"] = at
                self.condition.notify_all()

    def request(self, message, timeout_ms):
        with self.condition:
            if self.fault:
                return None
            raw = message.encode("ascii")
            call = dict(
                seat=self.seat, request=message, raw=bytearray(), chunks=[], writes=[]
            )

            def send():
                with self.condition:
                    if self.fault:
                        return
                    self.calls.append(call)
                    call["started"] = clock()
                    call["deadline"] = call["started"] + timeout_ms * 1_000_000
                    self.current = call
                    self.condition.notify_all()
                try:
                    # Keep the final byte back until the entire prefix has
                    # been written. A reply during a blocked prefix is early.
                    tail = memoryview(raw)[:-1]
                    while tail:
                        written = self.process.stdin.write(tail)
                        if not written:
                            raise BrokenPipeError
                        call["writes"].append([clock(), written])
                        tail = tail[written:]
                    if self.fault:
                        return
                    call["allowed"] = clock()
                    if self.process.stdin.write(raw[-1:]) != 1:
                        raise BrokenPipeError
                    sent = clock()
                    call["writes"].append([sent, 1])
                except (OSError, ValueError):
                    with self.condition:
                        call["write_error"] = clock()
                        self.fail("write", call["write_error"])
                    return
                with self.condition:
                    call["sent"] = sent
                    self.condition.notify_all()

            self.writer = threading.Thread(target=send, daemon=True)
            self.writer.start()
            if not self.condition.wait_for(
                lambda: "started" in call or self.fault, timeout=3
            ):
                raise RuntimeError("Judge could not schedule a write")
            while not self.fault and ("ended" not in call or "sent" not in call):
                remaining = (call["deadline"] - clock()) / 1e9
                if remaining <= 0:
                    self.fail("timeout")
                    break
                self.condition.wait(remaining)
            if self.fault:
                return None
            # The final byte authorizes the reply at write invocation.
            # A ready child can finish before the writer gets scheduled
            # again to record the successful return from that syscall.
            if call["sent"] > call["deadline"]:
                self.fail("timeout")
                return None
            try:
                return (
                    bytes(call["raw"])
                    .split(b"\n")[0]
                    .removesuffix(b"\r")
                    .decode("ascii")
                )
            except UnicodeError:
                self.fail("encoding")
                return None

    def close(self):
        with self.condition:
            self.closing = True
            if self.fault and self.process.poll() is None:
                self.process.kill()
        # Closing a pipe that another thread is writing can itself block.
        writer = getattr(self, "writer", None)
        if writer and writer.is_alive():
            writer.join(0.1)
            if writer.is_alive():
                self.process.kill()
                writer.join(2)
                if writer.is_alive():
                    raise RuntimeError("Blocked judge writer")
        self.process.stdin.close()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            with self.condition:
                self.fail("shutdown")
            self.process.kill()
            self.process.wait(timeout=2)
        self.reader.join(2)
        if self.reader.is_alive():
            raise RuntimeError("Unaccounted process still holds stdout")
        self.process.stdout.close()
        if self.process.returncode:
            with self.condition:
                self.fail("exit")
        for call in self.calls:
            call["raw"] = call["raw"].hex()
        return dict(
            closed=clock(),
            eof=self.eof,
            seat=self.seat,
            code=self.process.returncode,
            requests=len(self.calls),
            fault=self.fault,
        )
