"""Interactive smoke check for trusted CrystaPly submissions."""

import queue
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager

from games.amazons import verify as amazons

MARKER = ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<"


@contextmanager
def session(command, root, timeout):
    # Keep stdin open. A batch test with EOF cannot check flushing or live reads.
    proc = subprocess.Popen(
        command,
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    lines = queue.Queue(maxsize=4)

    def consume():
        while True:
            line = proc.stdout.readline(128)
            try:
                lines.put_nowait(line)
            except queue.Full:
                proc.kill()
                return
            if not line:
                return

    def receive(deadline):
        try:
            line = lines.get(timeout=max(0, deadline - time.monotonic()))
        except queue.Empty:
            raise ValueError("Timed out waiting for a flushed response") from None
        if not line.endswith(b"\n"):
            raise ValueError("Incomplete response from persistent bot")
        return line.decode("ascii").rstrip("\r\n")

    def expect_quiet(delay):
        try:
            lines.get(timeout=delay)
        except queue.Empty:
            return
        raise ValueError("Unexpected output or exit between requests")

    def request(text):
        # Withhold the newest opponent move on restart to expose premature replies.
        prefix, _, last = text.rstrip("\n").rpartition("\n")
        if prefix.count("\n") > 0:
            proc.stdin.write((prefix + "\n").encode("ascii"))
            proc.stdin.flush()
            expect_quiet(0.10)
            text = last + "\n"
        expect_quiet(0)
        deadline = time.monotonic() + timeout
        proc.stdin.write(text.encode("ascii"))
        proc.stdin.flush()
        move = receive(deadline)
        if receive(deadline) != MARKER:
            raise ValueError("Missing keep-running marker")
        expect_quiet(0.03)
        return move

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    try:
        yield request
        proc.stdin.close()
        proc.wait(timeout=timeout)
        reader.join(timeout)
        if (
            proc.returncode != 0
            or reader.is_alive()
            or lines.empty()
            or lines.get_nowait() != b""
        ):
            raise ValueError("Bot failed to exit cleanly or emitted extra output")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        reader.join()
        proc.stdout.close()
        proc.stdin.close()


def _expect_rejection(command, root, timeout, request, reason):
    # Both Rust entry points return Err on invalid input. A panic or crash
    # must fail the smoke check even when it produces no move.
    result = subprocess.run(
        command,
        cwd=root,
        input=request.encode("ascii"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )
    if result.returncode != 1 or result.stdout:
        raise ValueError(
            f"{reason} should cause exit 1 with empty stdout "
            f"(got exit {result.returncode} and {len(result.stdout)} stdout bytes)"
        )


def reject_invalid_restart(command, root, timeout, history, rules):
    # Both colors must consume the last entry, even on a midgame restart.
    invalid = "\n".join([*history[:-1], rules.FIRST]) + "\n"
    _expect_rejection(command, root, timeout, invalid, "Invalid restart history")


def hide_assets(stack, root, assets):
    """Remove temporary copies after the first round to detect per-turn reads."""
    root = root.resolve()
    for name, data in assets.items():
        path = root / name
        if path.resolve() != path or not path.is_relative_to(root) or path.is_symlink():
            raise ValueError("Unsafe temporary resource path")
        path.unlink()
        stack.callback(path.write_bytes, data)


def smoke_session(command, root, assets=None, timeout=5, rules=amazons):
    """Check live continuations and full-history restarts for both seats."""

    def start(stack, prior):
        request = [str(len(prior) // 2 + 1)]
        if len(prior) % 2 == 0:
            request.append(rules.FIRST)
        request.extend(prior)
        if len(prior) >= 2:
            reject_invalid_restart(command, root, timeout, request, rules)
        player = stack.enter_context(session(command, root, timeout))
        return player, player("\n".join(request) + "\n")

    board, history = rules.initial_board(), []
    for restart in (False, True):
        with ExitStack() as stack:
            players = []
            for turn in range(4):
                seat = turn % 2
                if turn < 2:
                    player, move = start(stack, history)
                    players.append(player)
                else:
                    move = players[seat](history[-1] + "\n")
                if not rules.play_move(board, seat, move):
                    raise ValueError("Illegal response in persistent session")
                history.append(move)
                if rules.finished(board):
                    break
                if assets and turn == 1:
                    hide_assets(stack, root, assets)
        if rules.finished(board):
            if len(history) < 4:
                raise ValueError("Game ended before both live continuations")
            # Ataxx can end on ply four or five. Test missing restarts on
            # independent, nonterminal prefixes once the assets are restored.
            restarted = len(players) if restart else 0
            for seat in range(restarted, 2):
                prior = history[: 2 + seat]
                position = rules.initial_board()
                for i, move in enumerate(prior):
                    valid = rules.play_move(position, i % 2, move)
                    if not valid or rules.finished(position):
                        raise ValueError("Invalid restart prefix")
                with ExitStack() as stack:
                    _, move = start(stack, prior)
                    if not rules.play_move(position, seat, move):
                        raise ValueError("Illegal response after restart")
            break
    return history
