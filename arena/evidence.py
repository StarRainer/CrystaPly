"""Review bounded process evidence without relying on a player's interpretation."""

from collections import Counter
import re

from botzone.smoke import MARKER
from .referee import CAP


def valid_line(line):
    return re.fullmatch(r"[0-9 \t]+", line) is not None


def inspect_call(call, fault, timeout_ms):
    """Account for the complete byte stream, including delayed extra lines."""
    raw = bytes.fromhex(call["raw"])
    events = call["chunks"]
    size = sum(n for _, n in events)
    if len(raw) != min(size, CAP) or (size > CAP) != call.get("truncated", False):
        raise ValueError("Inconsistent capture length")
    start = call["started"]
    end = call["deadline"]
    if timeout_ms is not None and end - start != timeout_ms * 1_000_000:
        raise ValueError("Clock budget differs from plan")
    if (
        not start < end
        or any(n <= 0 for _, n in events)
        or events != sorted(events, key=lambda e: e[0])
    ):
        raise ValueError("Invalid receive chronology")
    writes = call["writes"]
    if writes != sorted(writes, key=lambda e: e[0]) or any(
        t < start or n < 1 for t, n in writes
    ):
        raise ValueError("Invalid write chronology")
    sent = call.get("sent")
    if sent is not None:
        if (
            sum(n for _, n in writes) != len(call["request"].encode())
            or writes[-1] != [sent, 1]
            or not writes[-2][0] <= call["allowed"] <= sent
        ):
            raise ValueError("Incomplete request evidence")
    own = fault and fault["seat"] == call["seat"] and fault["at"] >= start
    failed = own and not call.get("accepted")
    first = events[0][0] if events else None
    if failed and fault["reason"] == "timeout":
        timely = sum(n for at, n in events if at <= end)
        if fault["at"] < end or (
            sent is not None
            and sent <= end
            and raw[:timely].count(b"\n") >= (2 if call["persistent"] else 1)
        ):
            raise ValueError("Timely frame incorrectly recorded as timeout")
    if size > CAP:
        issue = "output_limit"
    elif events and ("allowed" not in call or first < call["allowed"]):
        issue = "unsolicited"
    elif failed and fault["reason"] == "timeout" and fault["at"] >= end:
        issue = "timeout"
    elif (
        failed
        and fault["reason"] in ("exit", "write", "shutdown")
        and "ended" not in call
    ):
        issue = fault["reason"]
    else:
        if sent is None or sent > end or not events:
            raise ValueError("Missing timely response")
        lines = raw.split(b"\n")
        required = 2 if call["persistent"] else 1
        if len(lines) > required + 1 or (len(lines) == required + 1 and lines[-1]):
            issue = "extra_output"
        elif len(lines) != required + 1:
            raise ValueError("Missing frame")
        elif call["persistent"] and lines[1].removesuffix(b"\r") != MARKER.encode():
            issue = "marker"
        else:
            if (
                call.get("ended") != events[-1][0]
                or not call["allowed"] <= call["ended"] <= end
            ):
                raise ValueError("Inconsistent completion time")
            return
    if not own or fault["reason"] != issue:
        raise ValueError("Unsupported process fault")
    if issue == "write" and call.get("write_error") != fault["at"]:
        raise ValueError("Unsubstantiated write error")
    if (
        issue in ("extra_output", "marker", "output_limit", "unsolicited")
        and fault["at"] != events[-1][0]
    ):
        raise ValueError("Fault does not match captured output")
    return issue


def inspect_sessions(record, plan=None):
    calls = record["calls"]
    exits = record["exits"]
    fault = record["fault"]
    if not exits or (
        not calls and not (fault and (fault.get("raw") or fault["reason"] == "exit"))
    ):
        raise ValueError("Missing session evidence")
    if (
        fault
        and fault["reason"] not in ("illegal", "encoding")
        and all(e["fault"] != fault for e in exits)
    ):
        raise ValueError("Missing fault evidence")
    supported = set()
    counts = Counter()
    active = {}
    prior = None
    for call in calls:
        seat = call["seat"]
        if prior is not None and call["started"] < prior:
            raise ValueError("Overlapping turns")
        prior = call.get("ended")
        if plan:
            expected = plan["persistent"][int(seat == record["candidate"])]
            if call["persistent"] != expected:
                raise ValueError("Mismatch in process mode")
            elapsed = call["ply"] - len(record["opening"])
            if plan["restart"] and elapsed % plan["restart"] == 0:
                active.clear()
        sid = call["session"]
        if call["fresh"]:
            if sid in counts or (plan and seat in active):
                raise ValueError("Unexpected restart")
            active[seat] = sid
        if active.get(seat) != sid:
            raise ValueError("Wrong session")
        counts[sid] += 1
        if not call["persistent"]:
            del active[seat]
        issue = inspect_call(call, fault, plan["timeout_ms"] if plan else None)
        if issue:
            supported.add((sid, issue))
    seen = set()
    for e in exits:
        sid = e["session"]
        if type(e["code"]) is not int or (
            e["fault"] and e["fault"]["reason"] == "reader_error"
        ):
            raise ValueError("Incomplete process supervision")
        if e["fault"] and (
            e["fault"]["at"] > e["closed"] or e["fault"]["seat"] != e["seat"]
        ):
            raise ValueError("Session does not support penalty")
        if (
            sid in seen
            or e["requests"] != counts[sid]
            or (e["code"] and not e["fault"])
        ):
            raise ValueError("Missing requests or unexplained exit")
        if e["fault"] and (not fault or e["fault"]["seat"] != fault["seat"]):
            raise ValueError("Unaccounted process failure")
        if any(
            c["seat"] != e["seat"]
            or max(c["started"], c.get("sent", 0), *(t for t, _ in c["chunks"]))
            > e["closed"]
            for c in calls
            if c["session"] == sid
        ):
            raise ValueError("Invalid session order")
        if fault and fault == e["fault"]:
            if fault["reason"] == "exit" and (e.get("eof") == fault["at"] or e["code"]):
                supported.add((sid, "exit"))
            if fault["reason"] == "shutdown" and e["code"]:
                supported.add((sid, "shutdown"))
            if (
                fault["reason"] == "unsolicited"
                and fault.get("raw")
                and not counts[sid]
            ):
                size = fault["received"]
                if len(bytes.fromhex(fault["raw"])) == min(CAP, size) and fault[
                    "truncated"
                ] == (size > CAP):
                    supported.add((sid, "unsolicited"))
            if (sid, fault["reason"]) not in supported:
                raise ValueError("No evidence for recorded penalty")
        seen.add(sid)
    if not set(counts).issubset(seen):
        raise ValueError("Missing exit evidence")
